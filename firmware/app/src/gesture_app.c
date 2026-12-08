/**
 * @file    gesture_app.c
 * @brief   Main application state machine of the Gesture Translator firmware.
 *
 * Hand-keypoint pipeline (used by the website, messages 0x05 / 0x06):
 *   laptop: camera -> MediaPipe hand keypoints -> normalised features --USB/VCP-->
 *   STM32 : [int8 quantise] -> [two-hand MLP] / [one-hand MLP] (TFLM + CMSIS-NN)
 *        -> [decision] -> [temporal smoothing] -> 16x2 LCD + "RES,..." line --> laptop
 *
 * Image pipeline (gt-run, messages 0x01 / 0x02):
 *   laptop camera frame --USB/VCP--> [grayscale + crop + resize] -> [int8 quantise]
 *        -> [CNN] -> [temporal smoothing] -> "RES,..." line with the translated word
 */
#include "gesture_app.h"

#include <string.h>

#include "app_config.h"
#include "board_io.h"
#include "frame_protocol.h"
#include "gesture_classifier.h"
#include "gesture_labels.h"
#include "gesture_model_data.h"
#include "gesture_smoother.h"
#include "image_preprocessing.h"
#include "landmark_classifier.h"
#include "lcd_hd44780.h"
#include "lcd_view.h"
#include "stm32h7xx_hal.h"
#include "system_clock.h"
#include "vcp_uart.h"

typedef enum
{
    PACKET_OK = 0,
    PACKET_IDLE,          /* nothing received, not an error */
    PACKET_ERR_LINK,      /* timeout / overrun in the middle of a packet */
    PACKET_ERR_HEADER,
    PACKET_ERR_CRC,
} packet_status_t;

/* Raw camera frame from the laptop (AXI SRAM). */
static uint8_t s_frame_buffer[APP_MAX_FRAME_PAYLOAD_BYTES] APP_AXI_SRAM_SECTION __attribute__((aligned(32)));
/* Pre-processed grayscale model input (DTCM). */
static uint8_t s_model_gray[APP_MAX_MODEL_INPUT_PIXELS];

static int8_t             s_input_lut[256];
static gesture_smoother_t s_smoother;
static uint32_t           s_frame_sequence;
static uint32_t           s_last_heartbeat_ms;
static uint32_t           s_commit_led_until_ms;
static const char        *s_clock_source_name = "?";

static gesture_smoother_t s_landmark_smoother;
static lcd_view_t         s_lcd_view;
static lcd_status_t       s_lcd_status = LCD_ERR_NO_RESPONSE;
static char               s_lcd_shown[2][LCD_VIEW_COLUMNS + 1U];
static uint32_t           s_lcd_last_refresh_ms;

#define LCD_REFRESH_PERIOD_MS  50U

/* LCD data line -> backpack pin (for the start-up self-test report). */
static const char *const s_lcd_data_line_names[4] = {
    "DB4(backpack P4)", "DB5(backpack P5)",
    "DB6(backpack P6)", "DB7(backpack P7)",
};

/* ------------------------------------------------------------------------- */
/* Replies                                                                    */
/* ------------------------------------------------------------------------- */

static void send_info(void)
{
    const gesture_model_info_t *info = gesture_classifier_info();

    vcp_uart_printf("INFO,fw=%s,board=NUCLEO-H753ZI,cpu_mhz=%lu,clock=%s,input=%ux%u,classes=%u,"
                    "arena_used=%u,arena_size=%u,model_bytes=%u,model=%s\n",
                    APP_FIRMWARE_VERSION, (unsigned long)(SystemCoreClock / 1000000U), s_clock_source_name,
                    info->input_width, info->input_height, info->num_classes,
                    (unsigned)info->arena_used_bytes, (unsigned)APP_TENSOR_ARENA_BYTES,
                    g_gesture_model_data_len, g_gesture_model_tag);
    vcp_uart_printf("INFO,landmarks=1,lm_tag=%s,lm_models=%s,lm_arena_one=%u,lm_arena_two=%u,"
                    "lm_smoothing=%u/%u/%u,lcd=%s\n",
                    g_landmark_model_tag, g_landmark_model_origin,
                    (unsigned)landmark_classifier_info(LANDMARK_MODEL_ONE_HAND)->arena_used_bytes,
                    (unsigned)landmark_classifier_info(LANDMARK_MODEL_TWO_HAND)->arena_used_bytes,
                    LANDMARK_SMOOTHER_WINDOW_SIZE, LANDMARK_SMOOTHER_MIN_VOTES,
                    LANDMARK_SMOOTHER_MIN_CONFIDENCE_PM, (s_lcd_status == LCD_OK) ? "ok" : "missing");

    vcp_uart_write_string("LABELS");
    for (int i = 0; i < GESTURE_NUM_CLASSES; ++i)
    {
        vcp_uart_printf(",%s=%s", g_gesture_class_ids[i], g_gesture_words[i]);
    }
    vcp_uart_write_string("\n");
}

static void send_error(const char *code, const char *detail)
{
    vcp_uart_printf("ERR,%s,%s\n", code, detail);
}

/* ------------------------------------------------------------------------- */
/* Packet reception                                                           */
/* ------------------------------------------------------------------------- */

static packet_status_t receive_packet(frame_header_t *header)
{
    static const uint8_t magic[FRAME_PROTOCOL_MAGIC_LEN] = { 'G', 'T', 'F', 'R' };
    uint32_t matched = 0U;
    uint8_t  byte;

    /* 1. Find the magic. Garbage before it is skipped (self re-synchronising). */
    while (matched < FRAME_PROTOCOL_MAGIC_LEN)
    {
        const uint32_t timeout = (matched == 0U) ? APP_SYNC_BYTE_TIMEOUT_MS : APP_INTER_BYTE_TIMEOUT_MS;
        const vcp_uart_status_t status = vcp_uart_read(&byte, 1U, timeout);
        if (status == VCP_UART_TIMEOUT && matched == 0U)
        {
            return PACKET_IDLE;
        }
        if (status != VCP_UART_OK)
        {
            return PACKET_ERR_LINK;
        }
        if (byte == magic[matched])
        {
            matched++;
        }
        else
        {
            matched = (byte == magic[0]) ? 1U : 0U;
        }
    }

    /* 2. Header. */
    uint8_t raw_header[FRAME_PROTOCOL_HEADER_LEN];
    if (vcp_uart_read(raw_header, sizeof(raw_header), APP_INTER_BYTE_TIMEOUT_MS) != VCP_UART_OK)
    {
        return PACKET_ERR_LINK;
    }
    frame_protocol_decode_header(raw_header, header);
    if (frame_protocol_validate_header(header, sizeof(s_frame_buffer)) != FRAME_HEADER_OK)
    {
        return PACKET_ERR_HEADER;
    }

    /* 3. Payload + CRC. */
    uint8_t crc_bytes[FRAME_PROTOCOL_CRC_LEN];
    if (vcp_uart_read(s_frame_buffer, header->payload_len, APP_INTER_BYTE_TIMEOUT_MS) != VCP_UART_OK ||
        vcp_uart_read(crc_bytes, sizeof(crc_bytes), APP_INTER_BYTE_TIMEOUT_MS) != VCP_UART_OK)
    {
        return PACKET_ERR_LINK;
    }

    uint16_t crc = frame_protocol_crc16(FRAME_PROTOCOL_CRC_INIT, raw_header, sizeof(raw_header));
    crc = frame_protocol_crc16(crc, s_frame_buffer, header->payload_len);
    const uint16_t received_crc = (uint16_t)(crc_bytes[0] | (crc_bytes[1] << 8));

    return (crc == received_crc) ? PACKET_OK : PACKET_ERR_CRC;
}

/* ------------------------------------------------------------------------- */
/* Request handlers                                                           */
/* ------------------------------------------------------------------------- */

static bool preprocess_frame(const frame_header_t *header)
{
    const gesture_model_info_t *info = gesture_classifier_info();
    const image_frame_t frame = {
        .pixels       = s_frame_buffer,
        .width        = header->width,
        .height       = header->height,
        .pixel_format = header->pixel_format,
    };
    const image_roi_t roi = image_center_square_roi(header->width, header->height);
    return image_crop_resize_gray(&frame, roi, s_model_gray, info->input_width, info->input_height);
}

static void handle_classify_frame(const frame_header_t *header)
{
    const gesture_model_info_t *info = gesture_classifier_info();
    const size_t pixel_count = (size_t)info->input_width * info->input_height;

    board_led_set(BOARD_LED_YELLOW, true);

    const uint32_t t0 = system_cycle_counter_read();
    if (!preprocess_frame(header))
    {
        board_led_set(BOARD_LED_YELLOW, false);
        send_error("PREPROCESS", "invalid frame geometry");
        return;
    }
    image_quantize_int8(s_model_gray, pixel_count, s_input_lut, gesture_classifier_input());

    const uint32_t t1 = system_cycle_counter_read();
    gesture_prediction_t prediction;
    const gesture_classifier_status_t status = gesture_classifier_run(&prediction);
    const uint32_t t2 = system_cycle_counter_read();

    board_led_set(BOARD_LED_YELLOW, false);

    if (status != GESTURE_CLASSIFIER_OK)
    {
        send_error("INFERENCE", gesture_classifier_status_string(status));
        return;
    }

    const gesture_smoother_result_t smoothed =
        gesture_smoother_update(&s_smoother, prediction.class_index, prediction.confidence_permille);

    const char *committed_word = "";
    if (smoothed.committed_class != GESTURE_SMOOTHER_NO_CLASS)
    {
        committed_word        = g_gesture_words[smoothed.committed_class];
        s_commit_led_until_ms = HAL_GetTick() + APP_COMMIT_LED_HOLD_MS;
        board_led_set(BOARD_LED_GREEN, true);
    }

    s_frame_sequence++;
    vcp_uart_printf("RES,%lu,%d,%u,%d,%d,%lu,%lu,%s\n",
                    (unsigned long)s_frame_sequence,
                    prediction.class_index, prediction.confidence_permille,
                    smoothed.stable_class, smoothed.committed_class,
                    (unsigned long)system_cycles_to_us(t1 - t0),
                    (unsigned long)system_cycles_to_us(t2 - t1),
                    committed_word);
}

static void handle_preprocess_frame(const frame_header_t *header)
{
    const gesture_model_info_t *info = gesture_classifier_info();
    const size_t pixel_count = (size_t)info->input_width * info->input_height;

    if (!preprocess_frame(header))
    {
        send_error("PREPROCESS", "invalid frame geometry");
        return;
    }
    vcp_uart_printf("IMG,%u,%u,%u\n", info->input_width, info->input_height, (unsigned)pixel_count);
    vcp_uart_write(s_model_gray, pixel_count);
}

/* ------------------------------------------------------------------------- */
/* Hand-keypoint pipeline                                                      */
/* ------------------------------------------------------------------------- */

static void handle_classify_landmarks(const frame_header_t *header)
{
    const bool two_hands = (header->msg_type == FRAME_MSG_CLASSIFY_TWO_HANDS);
    const uint32_t expected = two_hands ? (LANDMARK_ONE_HAND_INPUTS + LANDMARK_TWO_HAND_INPUTS)
                                        : LANDMARK_ONE_HAND_INPUTS;
    const bool no_hand = (!two_hands && header->width == 0U);
    if (!no_hand && header->width != expected)
    {
        send_error("HEADER", "feature count does not match landmark_model_data.h (re-run gt-export-landmarks)");
        return;
    }

    /* The features arrive as little-endian float32 (= the Cortex-M7's own layout). */
    static float features[LANDMARK_ONE_HAND_INPUTS + LANDMARK_TWO_HAND_INPUTS];
    memcpy(features, s_frame_buffer, header->payload_len);

    board_led_set(BOARD_LED_YELLOW, true);
    const uint32_t t0 = system_cycle_counter_read();
    landmark_decision_t decision = { GESTURE_NONE_CLASS_INDEX, 1000U, LANDMARK_MODEL_NONE };
    landmark_classifier_status_t status = LANDMARK_CLASSIFIER_OK;
    if (!no_hand)
    {
        status = landmark_classifier_decide(features, two_hands ? &features[LANDMARK_ONE_HAND_INPUTS] : NULL,
                                            &decision);
    }
    const uint32_t t1 = system_cycle_counter_read();
    board_led_set(BOARD_LED_YELLOW, false);

    if (status != LANDMARK_CLASSIFIER_OK)
    {
        send_error("INFERENCE", landmark_classifier_status_string(status));
        return;
    }

    const gesture_smoother_result_t smoothed =
        gesture_smoother_update(&s_landmark_smoother, decision.class_index, decision.confidence_permille);
    const uint32_t now_ms = HAL_GetTick();

    const char *committed_word = "";
    if (smoothed.committed_class != GESTURE_SMOOTHER_NO_CLASS)
    {
        committed_word        = g_gesture_words[smoothed.committed_class];
        s_commit_led_until_ms = now_ms + APP_COMMIT_LED_HOLD_MS;
        board_led_set(BOARD_LED_GREEN, true);
        lcd_view_set_phrase(&s_lcd_view, committed_word, now_ms);
    }
    lcd_view_set_live(&s_lcd_view, no_hand ? NULL : g_gesture_class_ids[decision.class_index],
                      g_gesture_class_ids[GESTURE_NONE_CLASS_INDEX], decision.confidence_permille, now_ms);

    /* RES,<seq>,<class>,<permille>,<stable>,<committed>,<model 0/1/2>,<inference us>,<phrase>
     * (for the image pipeline the 6th field is the pre-processing time instead). */
    s_frame_sequence++;
    vcp_uart_printf("RES,%lu,%d,%u,%d,%d,%d,%lu,%s\n",
                    (unsigned long)s_frame_sequence, decision.class_index, decision.confidence_permille,
                    smoothed.stable_class, smoothed.committed_class, (int)decision.model,
                    (unsigned long)system_cycles_to_us(t1 - t0), committed_word);

    s_lcd_last_refresh_ms = 0U;          /* show the new frame right away */
}

/* ------------------------------------------------------------------------- */
/* LCD                                                                         */
/* ------------------------------------------------------------------------- */

static void lcd_start(void)
{
    s_lcd_status = lcd_init();
    s_lcd_shown[0][0] = s_lcd_shown[1][0] = '\0';
    if (s_lcd_status == LCD_OK)
    {
        vcp_uart_printf("LCD,OK,i2c=0x%02X\n", lcd_i2c_address());
        return;
    }
    vcp_uart_printf("ERR,LCD,%s", lcd_status_string(s_lcd_status));
    if (lcd_i2c_address() != 0U)
    {
        vcp_uart_printf(",i2c=0x%02X", lcd_i2c_address());
    }
    if (s_lcd_status == LCD_ERR_DATA_LINES)
    {
        for (unsigned i = 0; i < 4U; ++i)
        {
            if ((lcd_bad_data_lines() >> i) & 1U)
            {
                vcp_uart_printf(",%s", s_lcd_data_line_names[i]);
            }
        }
    }
    vcp_uart_write_string("\n");
}

static void lcd_refresh(void)
{
    const uint32_t now_ms = HAL_GetTick();
    if (!lcd_is_ready() || (now_ms - s_lcd_last_refresh_ms) < LCD_REFRESH_PERIOD_MS)
    {
        return;
    }
    s_lcd_last_refresh_ms = now_ms;

    char rows[2][LCD_VIEW_COLUMNS + 1U];
    lcd_view_render(&s_lcd_view, now_ms, rows[0], rows[1]);
    for (uint8_t r = 0; r < 2U; ++r)
    {
        if (strcmp(rows[r], s_lcd_shown[r]) != 0)       /* only rewrite rows that changed */
        {
            lcd_write_row(r, rows[r]);
            memcpy(s_lcd_shown[r], rows[r], sizeof(rows[r]));
        }
    }
}

static void update_status_leds(void)
{
    const uint32_t now_ms = HAL_GetTick();

    if ((int32_t)(now_ms - s_commit_led_until_ms) < 0)
    {
        return;   /* keep the green "word committed" light on */
    }
    if ((now_ms - s_last_heartbeat_ms) >= APP_HEARTBEAT_PERIOD_MS)
    {
        s_last_heartbeat_ms = now_ms;
        board_led_toggle(BOARD_LED_GREEN);
    }
}

/* ------------------------------------------------------------------------- */
/* Public API                                                                 */
/* ------------------------------------------------------------------------- */

bool gesture_app_init(const char *clock_source_name)
{
    s_clock_source_name = clock_source_name;

    const gesture_classifier_status_t status = gesture_classifier_init();
    if (status != GESTURE_CLASSIFIER_OK)
    {
        send_error("MODEL", gesture_classifier_status_string(status));
        return false;
    }

    const gesture_model_info_t *info = gesture_classifier_info();
    image_build_int8_lut(info->input_scale, info->input_zero_point, s_input_lut);

    gesture_smoother_init(&s_smoother, APP_SMOOTHER_WINDOW_SIZE, APP_SMOOTHER_MIN_VOTES,
                          APP_SMOOTHER_MIN_CONFIDENCE_PM, GESTURE_NONE_CLASS_INDEX);

    const landmark_classifier_status_t lm_status = landmark_classifier_init();
    if (lm_status != LANDMARK_CLASSIFIER_OK)
    {
        send_error("MODEL", landmark_classifier_status_string(lm_status));
        return false;
    }
    gesture_smoother_init(&s_landmark_smoother, LANDMARK_SMOOTHER_WINDOW_SIZE, LANDMARK_SMOOTHER_MIN_VOTES,
                          LANDMARK_SMOOTHER_MIN_CONFIDENCE_PM, GESTURE_NONE_CLASS_INDEX);

    lcd_view_init(&s_lcd_view);
    lcd_start();                          /* not fatal: the board also works without the LCD */
    lcd_refresh();

    vcp_uart_write_string("READY\n");
    send_info();
    return true;
}

void gesture_app_poll(void)
{
    update_status_leds();
    lcd_refresh();

    if (board_button_was_pressed())
    {
        /* B1: clear the phrase and re-check the LCD (handy while fixing a wire). */
        gesture_smoother_reset(&s_smoother);
        gesture_smoother_reset(&s_landmark_smoother);
        lcd_view_clear(&s_lcd_view);
        vcp_uart_write_string("EVT,BUTTON\n");
        lcd_start();
        s_lcd_last_refresh_ms = 0U;
    }

    frame_header_t header;
    switch (receive_packet(&header))
    {
        case PACKET_IDLE:
            return;
        case PACKET_ERR_LINK:
            send_error("LINK", "timeout or overrun inside packet");
            return;
        case PACKET_ERR_HEADER:
            send_error("HEADER", "invalid packet header");
            return;
        case PACKET_ERR_CRC:
            send_error("CRC", "checksum mismatch");
            return;
        case PACKET_OK:
            break;
    }

    switch (header.msg_type)
    {
        case FRAME_MSG_CLASSIFY_FRAME:   handle_classify_frame(&header);   break;
        case FRAME_MSG_PREPROCESS_FRAME: handle_preprocess_frame(&header); break;
        case FRAME_MSG_CLASSIFY_LANDMARKS:
        case FRAME_MSG_CLASSIFY_TWO_HANDS: handle_classify_landmarks(&header); break;
        case FRAME_MSG_GET_INFO:         send_info();                      break;
        case FRAME_MSG_RESET_SMOOTHER:
            gesture_smoother_reset(&s_smoother);
            gesture_smoother_reset(&s_landmark_smoother);
            vcp_uart_write_string("OK,RESET\n");
            break;
        default:
            send_error("HEADER", "unknown message type");
            break;
    }
}
