/**
 * @file    frame_protocol.c
 * @brief   Packet header decoding/validation and CRC-16 for the serial protocol.
 *          Hardware independent (also compiled into the laptop-side unit tests).
 */
#include "frame_protocol.h"

static uint16_t s_crc16_table[256];
static bool     s_crc16_table_ready = false;

static void build_crc16_table(void)
{
    for (uint32_t byte = 0; byte < 256U; ++byte)
    {
        uint16_t crc = (uint16_t)(byte << 8);
        for (int bit = 0; bit < 8; ++bit)
        {
            crc = (crc & 0x8000U) ? (uint16_t)((crc << 1) ^ 0x1021U) : (uint16_t)(crc << 1);
        }
        s_crc16_table[byte] = crc;
    }
    s_crc16_table_ready = true;
}

uint16_t frame_protocol_crc16(uint16_t crc, const uint8_t *data, size_t length)
{
    if (!s_crc16_table_ready)
    {
        build_crc16_table();
    }
    for (size_t i = 0; i < length; ++i)
    {
        crc = (uint16_t)((crc << 8) ^ s_crc16_table[((crc >> 8) ^ data[i]) & 0xFFU]);
    }
    return crc;
}

static uint16_t read_u16_le(const uint8_t *p)
{
    return (uint16_t)(p[0] | (p[1] << 8));
}

static uint32_t read_u32_le(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

void frame_protocol_decode_header(const uint8_t raw[FRAME_PROTOCOL_HEADER_LEN],
                                  frame_header_t *header)
{
    header->msg_type     = raw[0];
    header->pixel_format = raw[1];
    header->width        = read_u16_le(&raw[2]);
    header->height       = read_u16_le(&raw[4]);
    header->payload_len  = read_u32_le(&raw[6]);
}

uint32_t frame_protocol_bytes_per_pixel(uint8_t pixel_format)
{
    switch (pixel_format)
    {
        case FRAME_PIXEL_FORMAT_GRAY8:  return 1U;
        case FRAME_PIXEL_FORMAT_RGB565: return 2U;
        case FRAME_PIXEL_FORMAT_INT8_FEATURES:    return 1U;
        case FRAME_PIXEL_FORMAT_FLOAT32_FEATURES: return 4U;
        default:                        return 0U;
    }
}

frame_header_status_t frame_protocol_validate_header(const frame_header_t *header,
                                                     uint32_t max_payload_len)
{
    switch (header->msg_type)
    {
        case FRAME_MSG_GET_INFO:
        case FRAME_MSG_RESET_SMOOTHER:
            return (header->payload_len == 0U) ? FRAME_HEADER_OK : FRAME_HEADER_BAD_SIZE;

        case FRAME_MSG_CLASSIFY_FRAME:
        case FRAME_MSG_PREPROCESS_FRAME:
            if (header->pixel_format != FRAME_PIXEL_FORMAT_GRAY8 && header->pixel_format != FRAME_PIXEL_FORMAT_RGB565)
            {
                return FRAME_HEADER_BAD_FORMAT;
            }
            break;

        case FRAME_MSG_CLASSIFY_LANDMARKS:
        case FRAME_MSG_CLASSIFY_TWO_HANDS:
            /* A feature vector: one row; zero features = "no hand in view". */
            if (header->pixel_format != FRAME_PIXEL_FORMAT_FLOAT32_FEATURES)
            {
                return FRAME_HEADER_BAD_FORMAT;
            }
            if (header->height != 1U || header->payload_len != (uint32_t)header->width * 4U)
            {
                return FRAME_HEADER_BAD_SIZE;
            }
            return (header->payload_len > max_payload_len) ? FRAME_HEADER_TOO_LARGE : FRAME_HEADER_OK;

        default:
            return FRAME_HEADER_BAD_TYPE;
    }

    const uint32_t bytes_per_pixel = frame_protocol_bytes_per_pixel(header->pixel_format);
    if (bytes_per_pixel == 0U)
    {
        return FRAME_HEADER_BAD_FORMAT;
    }
    if (header->width == 0U || header->height == 0U ||
        header->payload_len != (uint32_t)header->width * header->height * bytes_per_pixel)
    {
        return FRAME_HEADER_BAD_SIZE;
    }
    if (header->payload_len > max_payload_len)
    {
        return FRAME_HEADER_TOO_LARGE;
    }
    return FRAME_HEADER_OK;
}
