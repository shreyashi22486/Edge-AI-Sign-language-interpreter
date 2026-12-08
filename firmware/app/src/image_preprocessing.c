/**
 * @file    image_preprocessing.c
 * @brief   Grayscale conversion, ROI crop, fixed-point bilinear resize, int8 quantisation.
 *          Hardware independent (also compiled into the laptop-side parity tests).
 */
#include "image_preprocessing.h"

#include <math.h>

#include "frame_protocol.h"

/* Bilinear sampling position of one output coordinate (8-bit fractional weight). */
typedef struct
{
    uint16_t index0;
    uint16_t index1;
    uint16_t weight1;   /* 0..255, weight of index1; index0 gets 256 - weight1 */
} sample_pos_t;

static sample_pos_t s_x_positions[IMAGE_PREPROCESSING_MAX_OUTPUT_SIDE];
static sample_pos_t s_y_positions[IMAGE_PREPROCESSING_MAX_OUTPUT_SIDE];

/*
 * Half-pixel-centre mapping in 16.16 fixed point:
 *   src = (dst + 0.5) * src_size / dst_size - 0.5
 */
static void compute_sample_positions(uint16_t src_size, uint16_t dst_size, sample_pos_t *positions)
{
    for (uint32_t d = 0; d < dst_size; ++d)
    {
        int64_t pos_fp = (((int64_t)(2U * d + 1U) * src_size) << 16) / (2 * (int64_t)dst_size) - 32768;
        if (pos_fp < 0)
        {
            pos_fp = 0;
        }
        uint32_t index0  = (uint32_t)(pos_fp >> 16);
        uint32_t weight1 = (uint32_t)((pos_fp >> 8) & 0xFF);

        if (index0 >= (uint32_t)(src_size - 1U))
        {
            index0  = src_size - 1U;
            weight1 = 0U;
        }
        positions[d].index0  = (uint16_t)index0;
        positions[d].index1  = (uint16_t)((index0 + 1U < src_size) ? index0 + 1U : index0);
        positions[d].weight1 = (uint16_t)weight1;
    }
}

/* ITU-R BT.601 luma with 8-bit integer weights (77 + 150 + 29 = 256). */
static inline uint8_t rgb565_to_gray(uint16_t rgb565)
{
    const uint32_t r5 = (rgb565 >> 11) & 0x1FU;
    const uint32_t g6 = (rgb565 >> 5) & 0x3FU;
    const uint32_t b5 = rgb565 & 0x1FU;
    const uint32_t r8 = (r5 << 3) | (r5 >> 2);
    const uint32_t g8 = (g6 << 2) | (g6 >> 4);
    const uint32_t b8 = (b5 << 3) | (b5 >> 2);
    return (uint8_t)((77U * r8 + 150U * g8 + 29U * b8) >> 8);
}

static inline uint32_t read_gray(const image_frame_t *frame, uint32_t x, uint32_t y)
{
    const uint32_t index = y * frame->width + x;
    if (frame->pixel_format == FRAME_PIXEL_FORMAT_RGB565)
    {
        const uint16_t value = (uint16_t)(frame->pixels[2U * index] | (frame->pixels[2U * index + 1U] << 8));
        return rgb565_to_gray(value);
    }
    return frame->pixels[index];
}

image_roi_t image_center_square_roi(uint16_t width, uint16_t height)
{
    image_roi_t roi;
    roi.side = (width < height) ? width : height;
    roi.x    = (uint16_t)((width - roi.side) / 2U);
    roi.y    = (uint16_t)((height - roi.side) / 2U);
    return roi;
}

bool image_crop_resize_gray(const image_frame_t *frame, image_roi_t roi,
                            uint8_t *out_gray, uint16_t out_width, uint16_t out_height)
{
    if (frame == NULL || frame->pixels == NULL || out_gray == NULL ||
        out_width == 0U || out_height == 0U ||
        out_width > IMAGE_PREPROCESSING_MAX_OUTPUT_SIDE ||
        out_height > IMAGE_PREPROCESSING_MAX_OUTPUT_SIDE ||
        roi.side == 0U ||
        (uint32_t)roi.x + roi.side > frame->width ||
        (uint32_t)roi.y + roi.side > frame->height ||
        frame_protocol_bytes_per_pixel(frame->pixel_format) == 0U)
    {
        return false;
    }

    compute_sample_positions(roi.side, out_width, s_x_positions);
    compute_sample_positions(roi.side, out_height, s_y_positions);

    for (uint32_t oy = 0; oy < out_height; ++oy)
    {
        const sample_pos_t py  = s_y_positions[oy];
        const uint32_t     y0  = roi.y + py.index0;
        const uint32_t     y1  = roi.y + py.index1;
        const uint32_t     wy1 = py.weight1;
        const uint32_t     wy0 = 256U - wy1;

        for (uint32_t ox = 0; ox < out_width; ++ox)
        {
            const sample_pos_t px  = s_x_positions[ox];
            const uint32_t     x0  = roi.x + px.index0;
            const uint32_t     x1  = roi.x + px.index1;
            const uint32_t     wx1 = px.weight1;
            const uint32_t     wx0 = 256U - wx1;

            const uint32_t top    = read_gray(frame, x0, y0) * wx0 + read_gray(frame, x1, y0) * wx1;
            const uint32_t bottom = read_gray(frame, x0, y1) * wx0 + read_gray(frame, x1, y1) * wx1;

            out_gray[oy * out_width + ox] = (uint8_t)((top * wy0 + bottom * wy1 + 32768U) >> 16);
        }
    }
    return true;
}

void image_build_int8_lut(float input_scale, int32_t input_zero_point, int8_t lut[256])
{
    for (int pixel = 0; pixel < 256; ++pixel)
    {
        const float real = (float)pixel / 255.0f;
        long q = lroundf(real / input_scale) + input_zero_point;
        if (q < -128)
        {
            q = -128;
        }
        if (q > 127)
        {
            q = 127;
        }
        lut[pixel] = (int8_t)q;
    }
}

void image_quantize_int8(const uint8_t *src, size_t count, const int8_t lut[256], int8_t *dst)
{
    for (size_t i = 0; i < count; ++i)
    {
        dst[i] = lut[src[i]];
    }
}
