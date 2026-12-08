/**
 * @file    image_preprocessing.h
 * @brief   On-MCU image pre-processing: grayscale -> hand-region crop -> resize -> int8.
 *
 * The hand region is the centred square of the camera frame (the laptop preview
 * draws the same box so the signer knows where to place the hand).
 *
 * The resize is a fixed-point bilinear filter with half-pixel centres. It is
 * re-implemented bit-exactly in python/gesture_common/image_preprocessing.py so
 * that training data is identical to what the MCU feeds the network
 * (verified by tests/test_firmware_parity.py).
 */
#ifndef IMAGE_PREPROCESSING_H
#define IMAGE_PREPROCESSING_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define IMAGE_PREPROCESSING_MAX_OUTPUT_SIDE  256U

typedef struct
{
    const uint8_t *pixels;        /* GRAY8 or RGB565 (little-endian) */
    uint16_t       width;
    uint16_t       height;
    uint8_t        pixel_format;  /* frame_pixel_format_t */
} image_frame_t;

typedef struct
{
    uint16_t x;
    uint16_t y;
    uint16_t side;
} image_roi_t;

/** Centred square region of interest (side = min(width, height)). */
image_roi_t image_center_square_roi(uint16_t width, uint16_t height);

/**
 * Converts to grayscale, crops @p roi and resizes it to out_width x out_height.
 * @return false on invalid arguments.
 */
bool image_crop_resize_gray(const image_frame_t *frame, image_roi_t roi,
                            uint8_t *out_gray, uint16_t out_width, uint16_t out_height);

/**
 * Builds the uint8 pixel -> int8 tensor value lookup table for a model input
 * quantised as  real = (q - zero_point) * scale  with real = pixel / 255.
 */
void image_build_int8_lut(float input_scale, int32_t input_zero_point, int8_t lut[256]);

/** Applies the lookup table: dst[i] = lut[src[i]]. */
void image_quantize_int8(const uint8_t *src, size_t count, const int8_t lut[256], int8_t *dst);

#ifdef __cplusplus
}
#endif

#endif /* IMAGE_PREPROCESSING_H */
