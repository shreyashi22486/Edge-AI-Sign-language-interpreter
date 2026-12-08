/**
 * @file    app_config.h
 * @brief   Application-level constants of the Gesture Translator firmware.
 *
 * Values that must match the laptop side are mirrored in
 * config/gesture_config.json (baud rate, smoothing parameters).
 */
#ifndef APP_CONFIG_H
#define APP_CONFIG_H

#define APP_FIRMWARE_VERSION            "2.0.0"

/* ---- Serial link ---------------------------------------------------------- */
#ifndef APP_VCP_BAUD_RATE
#define APP_VCP_BAUD_RATE               921600U
#endif
#define APP_SYNC_BYTE_TIMEOUT_MS        20U    /* idle poll period while waiting for a packet */
#define APP_INTER_BYTE_TIMEOUT_MS       100U   /* max gap inside a packet */

/* ---- Frame buffers --------------------------------------------------------- */
/* Largest camera frame accepted from the laptop: 320x240 GRAY8 or 160x120 RGB565x2. */
#define APP_MAX_FRAME_PAYLOAD_BYTES     (320U * 240U)
/* Largest model input supported by the pre-processing buffer. */
#define APP_MAX_MODEL_INPUT_PIXELS      (128U * 128U)

/* Big buffers go to the 512 KB AXI SRAM (section defined in the linker script).
 * The attribute is dropped when the same sources are compiled on a PC for tests. */
#if defined(__arm__)
#define APP_AXI_SRAM_SECTION            __attribute__((section(".axi_sram")))
#else
#define APP_AXI_SRAM_SECTION
#endif

/* ---- TensorFlow Lite Micro ------------------------------------------------ */
/* Lives in the 512 KB AXI SRAM (D1 domain). */
#ifndef APP_TENSOR_ARENA_BYTES
#define APP_TENSOR_ARENA_BYTES          (384U * 1024U)
#endif

/* Each of the two hand-keypoint models (one-hand, two-hand) gets its own small
 * arena in the DTCM; the boot INFO line reports how much is really used. */
#ifndef APP_LANDMARK_ARENA_BYTES
#define APP_LANDMARK_ARENA_BYTES        (16U * 1024U)
#endif

/* ---- Temporal smoothing of the image CNN (the hand-keypoint models use the
 *      website's values, LANDMARK_SMOOTHER_* in landmark_model_data.h) ------- */
#define APP_SMOOTHER_WINDOW_SIZE        5U
#define APP_SMOOTHER_MIN_VOTES          3U
#define APP_SMOOTHER_MIN_CONFIDENCE_PM  600U   /* per-mille, i.e. 60 % */

/* ---- LEDs ------------------------------------------------------------------ */
#define APP_HEARTBEAT_PERIOD_MS         500U
#define APP_COMMIT_LED_HOLD_MS          400U

#endif /* APP_CONFIG_H */
