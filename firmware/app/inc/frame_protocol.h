/**
 * @file    frame_protocol.h
 * @brief   Binary packet format used by the laptop to send camera frames/commands.
 *
 * Laptop -> MCU packet (little-endian), see docs/serial_protocol.md:
 *
 *   offset size field
 *   0      4    magic          "GTFR"
 *   4      1    msg_type       frame_msg_type_t
 *   5      1    pixel_format   frame_pixel_format_t
 *   6      2    width          pixels, or number of features (0 for commands)
 *   8      2    height         pixels, or 1 for features (0 for commands)
 *   10     4    payload_len    bytes  (= width*height*bytes_per_pixel)
 *   14     N    payload
 *   14+N   2    crc16          CRC-16/CCITT-FALSE over bytes [4 .. 14+N)
 *
 * MCU -> laptop replies are newline-terminated ASCII lines (RES, INFO, ...),
 * except the raw pixel block that follows an "IMG" line.
 */
#ifndef FRAME_PROTOCOL_H
#define FRAME_PROTOCOL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define FRAME_PROTOCOL_MAGIC          "GTFR"
#define FRAME_PROTOCOL_MAGIC_LEN      4U
#define FRAME_PROTOCOL_HEADER_LEN     10U   /* bytes after the magic, covered by the CRC */
#define FRAME_PROTOCOL_CRC_LEN        2U
#define FRAME_PROTOCOL_CRC_INIT       0xFFFFU

#ifdef __cplusplus
extern "C" {
#endif

typedef enum
{
    FRAME_MSG_CLASSIFY_FRAME   = 0x01, /* pre-process + classify, reply "RES,..."  */
    FRAME_MSG_PREPROCESS_FRAME = 0x02, /* pre-process only, reply "IMG,..." + pixels */
    FRAME_MSG_GET_INFO         = 0x03, /* reply "INFO,..." and "LABELS,..."         */
    FRAME_MSG_RESET_SMOOTHER   = 0x04, /* reply "OK,RESET"                          */
    FRAME_MSG_CLASSIFY_LANDMARKS = 0x05, /* one hand: 42 float32 features (0 = no hand), reply "RES,..." */
    FRAME_MSG_CLASSIFY_TWO_HANDS = 0x06, /* two hands: 42 one-hand + 87 two-hand float32, reply "RES,..." */
} frame_msg_type_t;

typedef enum
{
    FRAME_PIXEL_FORMAT_GRAY8  = 0,   /* 1 byte per pixel (camera Y channel)  */
    FRAME_PIXEL_FORMAT_RGB565 = 1,   /* 2 bytes per pixel, little-endian     */
    FRAME_PIXEL_FORMAT_INT8_FEATURES    = 2,   /* feature vector, width = count, height = 1 */
    FRAME_PIXEL_FORMAT_FLOAT32_FEATURES = 3,   /* IEEE-754 little-endian, width = count, height = 1 */
} frame_pixel_format_t;

typedef struct
{
    uint8_t  msg_type;
    uint8_t  pixel_format;
    uint16_t width;
    uint16_t height;
    uint32_t payload_len;
} frame_header_t;

typedef enum
{
    FRAME_HEADER_OK = 0,
    FRAME_HEADER_BAD_TYPE,
    FRAME_HEADER_BAD_FORMAT,
    FRAME_HEADER_BAD_SIZE,
    FRAME_HEADER_TOO_LARGE,
} frame_header_status_t;

/** CRC-16/CCITT-FALSE (poly 0x1021). Pass FRAME_PROTOCOL_CRC_INIT to start. */
uint16_t frame_protocol_crc16(uint16_t crc, const uint8_t *data, size_t length);

/** Decodes the 10 header bytes that follow the magic. */
void frame_protocol_decode_header(const uint8_t raw[FRAME_PROTOCOL_HEADER_LEN],
                                  frame_header_t *header);

/** Checks type, pixel format and that payload_len is consistent and fits. */
frame_header_status_t frame_protocol_validate_header(const frame_header_t *header,
                                                     uint32_t max_payload_len);

/** Bytes per pixel of a pixel format (0 if unknown). */
uint32_t frame_protocol_bytes_per_pixel(uint8_t pixel_format);

#ifdef __cplusplus
}
#endif

#endif /* FRAME_PROTOCOL_H */
