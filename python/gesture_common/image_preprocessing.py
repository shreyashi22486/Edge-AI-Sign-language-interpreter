"""Bit-exact Python port of firmware/app/src/image_preprocessing.c.

The pipeline is:

    laptop webcam (BGR, any size)
      -> camera_frame_from_bgr()      "camera sensor": 4:3 crop, 160x120, grayscale
      ===== everything below runs on the STM32 in the real system =====
      -> center_square_roi()          hand region = centred square
      -> crop_resize_gray()           fixed-point bilinear resize to 96x96
      -> quantize_int8()              uint8 pixel -> int8 tensor via lookup table
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Roi(NamedTuple):
    x: int
    y: int
    side: int


# ----------------------------------------------------------------------------
# Laptop side: emulate a small camera sensor
# ----------------------------------------------------------------------------

def camera_frame_color_from_bgr(frame_bgr: np.ndarray, width: int, height: int) -> np.ndarray:
    """Crops a webcam image to the target aspect ratio and downsizes it (BGR),
    i.e. what a small colour camera sensor (e.g. QQVGA RGB565) would capture."""
    import cv2  # local import: firmware parity tests do not need OpenCV

    src_h, src_w = frame_bgr.shape[:2]
    target_aspect = width / height
    if src_w / src_h > target_aspect:
        crop_w = int(round(src_h * target_aspect))
        x0 = (src_w - crop_w) // 2
        frame_bgr = frame_bgr[:, x0:x0 + crop_w]
    else:
        crop_h = int(round(src_w / target_aspect))
        y0 = (src_h - crop_h) // 2
        frame_bgr = frame_bgr[y0:y0 + crop_h, :]
    return cv2.resize(frame_bgr, (width, height), interpolation=cv2.INTER_AREA)


def camera_frame_from_bgr(frame_bgr: np.ndarray, width: int, height: int) -> np.ndarray:
    """Same as camera_frame_color_from_bgr() but 8-bit grayscale (the sensor's Y channel)."""
    import cv2

    return cv2.cvtColor(camera_frame_color_from_bgr(frame_bgr, width, height), cv2.COLOR_BGR2GRAY)


def bgr_to_rgb565_bytes(frame_bgr: np.ndarray) -> bytes:
    """Packs a BGR image as little-endian RGB565 (what a colour camera would output)."""
    b = frame_bgr[..., 0].astype(np.uint16)
    g = frame_bgr[..., 1].astype(np.uint16)
    r = frame_bgr[..., 2].astype(np.uint16)
    rgb565 = ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)
    return rgb565.astype("<u2").tobytes()


# ----------------------------------------------------------------------------
# MCU side (mirrors the C code exactly)
# ----------------------------------------------------------------------------

def rgb565_to_gray(rgb565: np.ndarray) -> np.ndarray:
    v = rgb565.astype(np.uint32)
    r5, g6, b5 = (v >> 11) & 0x1F, (v >> 5) & 0x3F, v & 0x1F
    r8 = (r5 << 3) | (r5 >> 2)
    g8 = (g6 << 2) | (g6 >> 4)
    b8 = (b5 << 3) | (b5 >> 2)
    return ((77 * r8 + 150 * g8 + 29 * b8) >> 8).astype(np.uint8)


def center_square_roi(width: int, height: int) -> Roi:
    side = min(width, height)
    return Roi((width - side) // 2, (height - side) // 2, side)


def _sample_positions(src_size: int, dst_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.arange(dst_size, dtype=np.int64)
    pos_fp = (((2 * d + 1) * src_size) << 16) // (2 * dst_size) - 32768
    pos_fp = np.maximum(pos_fp, 0)
    index0 = pos_fp >> 16
    weight1 = (pos_fp >> 8) & 0xFF
    at_edge = index0 >= src_size - 1
    index0 = np.where(at_edge, src_size - 1, index0)
    weight1 = np.where(at_edge, 0, weight1)
    index1 = np.minimum(index0 + 1, src_size - 1)
    return index0, index1, weight1


def crop_resize_gray(gray: np.ndarray, out_width: int, out_height: int,
                     roi: Roi | None = None) -> np.ndarray:
    """Crops `roi` (default: centred square) from a uint8 grayscale frame and
    resizes it with the firmware's fixed-point bilinear filter."""
    if gray.dtype != np.uint8 or gray.ndim != 2:
        raise ValueError("expected a 2-D uint8 grayscale image")
    height, width = gray.shape
    roi = roi or center_square_roi(width, height)

    x0, x1, wx1 = _sample_positions(roi.side, out_width)
    y0, y1, wy1 = _sample_positions(roi.side, out_height)
    x0, x1 = x0 + roi.x, x1 + roi.x
    y0, y1 = y0 + roi.y, y1 + roi.y

    img = gray.astype(np.int64)
    wx0 = (256 - wx1)[None, :]
    wx1 = wx1[None, :]
    wy0 = (256 - wy1)[:, None]
    wy1 = wy1[:, None]

    top = img[y0][:, x0] * wx0 + img[y0][:, x1] * wx1
    bottom = img[y1][:, x0] * wx0 + img[y1][:, x1] * wx1
    return ((top * wy0 + bottom * wy1 + 32768) >> 16).astype(np.uint8)


def build_int8_lut(input_scale: float, input_zero_point: int) -> np.ndarray:
    """uint8 pixel -> int8 tensor value, identical to image_build_int8_lut() in C
    (float32 maths and lroundf's round-half-away-from-zero)."""
    pixels = np.arange(256, dtype=np.float32)
    real = pixels / np.float32(255.0)
    scaled = real / np.float32(input_scale)
    rounded = np.sign(scaled) * np.floor(np.abs(scaled) + np.float32(0.5))
    q = rounded.astype(np.int64) + int(input_zero_point)
    return np.clip(q, -128, 127).astype(np.int8)


def quantize_int8(gray: np.ndarray, lut: np.ndarray) -> np.ndarray:
    return lut[gray]


def model_input_from_frame(frame_gray: np.ndarray, input_width: int, input_height: int) -> np.ndarray:
    """Full MCU pre-processing of one camera frame -> uint8 model input image."""
    return crop_resize_gray(frame_gray, input_width, input_height)
