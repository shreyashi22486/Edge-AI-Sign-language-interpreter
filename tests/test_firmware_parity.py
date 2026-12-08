"""Checks that the firmware C code and the Python tools compute *identical* results.

This is what guarantees that the images used for training are exactly the
images the STM32 feeds its network, and that the laptop-only simulation
behaves like the board.
"""
from __future__ import annotations

import ctypes
import subprocess

import numpy as np
import pytest

from gesture_common.gesture_smoother import GestureSmoother
from gesture_common.image_preprocessing import (Roi, build_int8_lut, center_square_roi,
                                                crop_resize_gray, rgb565_to_gray)
from gesture_common.serial_protocol import crc16_ccitt


class ImageFrame(ctypes.Structure):
    _fields_ = [("pixels", ctypes.c_void_p), ("width", ctypes.c_uint16),
                ("height", ctypes.c_uint16), ("pixel_format", ctypes.c_uint8)]


class ImageRoi(ctypes.Structure):
    _fields_ = [("x", ctypes.c_uint16), ("y", ctypes.c_uint16), ("side", ctypes.c_uint16)]


class SmootherResult(ctypes.Structure):
    _fields_ = [("stable_class", ctypes.c_int16), ("committed_class", ctypes.c_int16)]


@pytest.fixture(scope="module")
def lib(firmware_logic):
    firmware_logic.frame_protocol_crc16.restype = ctypes.c_uint16
    firmware_logic.frame_protocol_crc16.argtypes = [ctypes.c_uint16, ctypes.c_char_p, ctypes.c_size_t]
    firmware_logic.image_center_square_roi.restype = ImageRoi
    firmware_logic.image_center_square_roi.argtypes = [ctypes.c_uint16, ctypes.c_uint16]
    firmware_logic.image_crop_resize_gray.restype = ctypes.c_bool
    firmware_logic.image_crop_resize_gray.argtypes = [ctypes.POINTER(ImageFrame), ImageRoi, ctypes.c_void_p,
                                                      ctypes.c_uint16, ctypes.c_uint16]
    firmware_logic.image_build_int8_lut.argtypes = [ctypes.c_float, ctypes.c_int32, ctypes.c_void_p]
    firmware_logic.gesture_smoother_init.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8,
                                                     ctypes.c_uint16, ctypes.c_int16]
    firmware_logic.gesture_smoother_update.restype = SmootherResult
    firmware_logic.gesture_smoother_update.argtypes = [ctypes.c_void_p, ctypes.c_int16, ctypes.c_uint16]
    return firmware_logic


def c_crop_resize(lib, pixels: np.ndarray, width: int, height: int, pixel_format: int,
                  out_w: int, out_h: int, roi: Roi | None = None) -> np.ndarray:
    pixels = np.ascontiguousarray(pixels)
    frame = ImageFrame(pixels.ctypes.data, width, height, pixel_format)
    roi = roi or center_square_roi(width, height)
    out = np.zeros((out_h, out_w), dtype=np.uint8)
    ok = lib.image_crop_resize_gray(ctypes.byref(frame), ImageRoi(*roi), out.ctypes.data, out_w, out_h)
    assert ok
    return out


def test_crc16_matches(lib):
    rng = np.random.default_rng(1)
    for length in (0, 1, 10, 1000, 19200):
        data = rng.integers(0, 256, length, dtype=np.uint8).tobytes()
        assert lib.frame_protocol_crc16(0xFFFF, data, length) == crc16_ccitt(data)
    assert crc16_ccitt(b"123456789") == 0x29B1   # CRC-16/CCITT-FALSE check value


@pytest.mark.parametrize("width,height", [(160, 120), (120, 160), (320, 240), (97, 61), (96, 96)])
@pytest.mark.parametrize("out_side", [96, 64, 128])
def test_center_roi_and_resize_gray8_match(lib, width, height, out_side):
    rng = np.random.default_rng(width * 1000 + height + out_side)
    frame = rng.integers(0, 256, (height, width), dtype=np.uint8)

    c_roi = lib.image_center_square_roi(width, height)
    assert (c_roi.x, c_roi.y, c_roi.side) == tuple(center_square_roi(width, height))

    expected = crop_resize_gray(frame, out_side, out_side)
    actual = c_crop_resize(lib, frame, width, height, 0, out_side, out_side)
    np.testing.assert_array_equal(actual, expected)


def test_custom_roi_matches(lib):
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, (120, 160), dtype=np.uint8)
    roi = Roi(30, 10, 77)
    np.testing.assert_array_equal(c_crop_resize(lib, frame, 160, 120, 0, 96, 96, roi),
                                  crop_resize_gray(frame, 96, 96, roi))


def test_rgb565_path_matches(lib):
    rng = np.random.default_rng(3)
    rgb565 = rng.integers(0, 65536, (120, 160), dtype=np.uint16)
    payload = np.frombuffer(rgb565.astype("<u2").tobytes(), dtype=np.uint8)
    expected = crop_resize_gray(rgb565_to_gray(rgb565), 96, 96)
    actual = c_crop_resize(lib, payload, 160, 120, 1, 96, 96)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("scale,zero_point", [(1 / 255, -128), (0.0039215689, -128), (0.0078125, 0),
                                              (0.0123, -3), (1 / 128, -128)])
def test_int8_lut_matches(lib, scale, zero_point):
    c_lut = np.zeros(256, dtype=np.int8)
    lib.image_build_int8_lut(scale, zero_point, c_lut.ctypes.data)
    np.testing.assert_array_equal(c_lut, build_int8_lut(scale, zero_point))


@pytest.mark.parametrize("window,votes,threshold", [(5, 3, 600), (4, 4, 500), (8, 3, 0), (1, 1, 900)])
def test_smoother_matches(lib, window, votes, threshold):
    rng = np.random.default_rng(window * 10 + votes)
    c_state = ctypes.create_string_buffer(256)
    lib.gesture_smoother_init(c_state, window, votes, threshold, 0)
    py = GestureSmoother(window, votes, threshold, none_class=0)

    # Sticky random sequence: classes persist for a while, like a real signer.
    current = 0
    for _ in range(2000):
        if rng.random() < 0.15:
            current = int(rng.integers(0, 7))
        cls = current if rng.random() < 0.8 else int(rng.integers(0, 7))
        conf = int(rng.integers(0, 1001))
        c_res = lib.gesture_smoother_update(c_state, cls, conf)
        p_res = py.update(cls, conf)
        assert (c_res.stable_class, c_res.committed_class) == (p_res.stable_class, p_res.committed_class)


def test_smoother_commits_once_per_gesture():
    s = GestureSmoother(window_size=5, min_votes=3, min_confidence_permille=600, none_class=0)
    committed = [s.update(cls, 900).committed_class for cls in [1] * 10 + [0] * 5 + [1] * 5 + [2] * 5]
    assert [c for c in committed if c != -1] == [1, 1, 2]


def test_firmware_inference_matches_tflite(firmware_sim_build):
    pytest.importorskip("tensorflow")
    from gesture_common.config import MODELS_DIR
    from gesture_common.tflite_classifier import Int8TfliteClassifier

    model_path = MODELS_DIR / "gesture_cnn_int8.tflite"
    if not model_path.exists():
        pytest.skip("no exported model (run gt-export)")
    clf = Int8TfliteClassifier(model_path)

    rng = np.random.default_rng(5)
    images = [rng.integers(0, 256, (clf.input_height, clf.input_width), dtype=np.uint8) for _ in range(12)]
    yy, xx = np.mgrid[0:clf.input_height, 0:clf.input_width]
    images += [((xx * 2 + yy) % 256).astype(np.uint8), np.full_like(images[0], 30),
               np.full_like(images[0], 220)]

    stdin = b"".join(img.tobytes() for img in images)
    out = subprocess.run([str(firmware_sim_build / "firmware_inference_sim")], input=stdin,
                         capture_output=True, check=True).stdout.decode().split("\n")
    assert out[0].startswith("INFO")
    sim = [tuple(map(int, line.split())) for line in out[1:] if line.strip()]
    assert len(sim) == len(images)

    # Both sides use the reference int8 kernels: results must be identical.
    for img, (c_class, c_permille) in zip(images, sim):
        assert (c_class, c_permille) == clf.predict(img)
