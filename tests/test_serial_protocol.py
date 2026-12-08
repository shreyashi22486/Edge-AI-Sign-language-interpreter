"""Packet building/parsing on the laptop side, cross-checked with the firmware validator."""
from __future__ import annotations

import ctypes
import struct

import pytest

import numpy as np

from gesture_common.serial_protocol import (MAGIC, MessageType, PixelFormat, build_landmark_packet, build_packet,
                                            crc16_ccitt, parse_key_value_line, parse_result_line)


class FrameHeader(ctypes.Structure):
    _fields_ = [("msg_type", ctypes.c_uint8), ("pixel_format", ctypes.c_uint8), ("width", ctypes.c_uint16),
                ("height", ctypes.c_uint16), ("payload_len", ctypes.c_uint32)]


def test_packet_layout():
    payload = bytes(range(12))
    packet = build_packet(MessageType.CLASSIFY_FRAME, PixelFormat.GRAY8, 4, 3, payload)
    assert packet[:4] == MAGIC
    msg_type, fmt, w, h, n = struct.unpack("<BBHHI", packet[4:14])
    assert (msg_type, fmt, w, h, n) == (1, 0, 4, 3, 12)
    assert packet[14:26] == payload
    assert struct.unpack("<H", packet[26:])[0] == crc16_ccitt(packet[4:26])


def test_firmware_accepts_python_headers(firmware_logic):
    lib = firmware_logic
    lib.frame_protocol_decode_header.argtypes = [ctypes.c_char_p, ctypes.POINTER(FrameHeader)]
    lib.frame_protocol_validate_header.argtypes = [ctypes.POINTER(FrameHeader), ctypes.c_uint32]
    lib.frame_protocol_validate_header.restype = ctypes.c_int

    def validate(packet: bytes, max_payload: int = 320 * 240) -> tuple[int, FrameHeader]:
        header = FrameHeader()
        lib.frame_protocol_decode_header(packet[4:14], ctypes.byref(header))
        return lib.frame_protocol_validate_header(ctypes.byref(header), max_payload), header

    status, header = validate(build_packet(MessageType.CLASSIFY_FRAME, PixelFormat.GRAY8, 160, 120,
                                           bytes(160 * 120)))
    assert status == 0 and (header.width, header.height, header.payload_len) == (160, 120, 19200)
    assert validate(build_packet(MessageType.PREPROCESS_FRAME, PixelFormat.RGB565, 160, 120,
                                 bytes(160 * 120 * 2)))[0] == 0
    assert validate(build_packet(MessageType.GET_INFO))[0] == 0
    assert validate(build_packet(MessageType.RESET_SMOOTHER))[0] == 0
    # wrong payload size, oversize frame, unknown type
    assert validate(build_packet(MessageType.CLASSIFY_FRAME, PixelFormat.GRAY8, 160, 120, bytes(100)))[0] != 0
    assert validate(build_packet(MessageType.CLASSIFY_FRAME, PixelFormat.GRAY8, 640, 480,
                                 bytes(640 * 480)))[0] != 0
    bad = bytearray(build_packet(MessageType.GET_INFO))
    bad[4] = 0x7F
    assert validate(bytes(bad))[0] != 0

    # hand-keypoint frames (firmware 2.x)
    one, two = np.linspace(-1, 1, 42), np.linspace(-2, 2, 87)
    status, header = validate(build_landmark_packet(one))
    assert status == 0 and (header.msg_type, header.width, header.payload_len) == (5, 42, 168)
    status, header = validate(build_landmark_packet(one, two))
    assert status == 0 and (header.msg_type, header.width, header.payload_len) == (6, 129, 516)
    status, header = validate(build_landmark_packet(None))
    assert status == 0 and (header.msg_type, header.width, header.payload_len) == (5, 0, 0)
    # features must be float32 rows; images must be pixels
    assert validate(build_packet(MessageType.CLASSIFY_LANDMARKS, PixelFormat.GRAY8, 42, 1, bytes(42)))[0] != 0
    assert validate(build_packet(MessageType.CLASSIFY_LANDMARKS, PixelFormat.FLOAT32_FEATURES, 42, 2,
                                 bytes(42 * 4)))[0] != 0
    assert validate(build_packet(MessageType.CLASSIFY_FRAME, PixelFormat.FLOAT32_FEATURES, 10, 1,
                                 bytes(40)))[0] != 0


def test_landmark_packet_carries_float32_little_endian():
    one = np.array([0.5, -0.25] * 21, dtype=np.float64)
    packet = build_landmark_packet(one)
    assert np.array_equal(np.frombuffer(packet[14:-2], dtype="<f4"), one.astype(np.float32))


def test_parse_result_line_with_spaces_in_word():
    res = parse_result_line("RES,42,6,913,6,6,1830,24510,THANK YOU")
    assert res.sequence == 42 and res.class_index == 6 and res.confidence == pytest.approx(0.913)
    assert res.committed_class == 6 and res.committed_word == "THANK YOU"
    assert res.preprocess_us == 1830 and res.inference_us == 24510


def test_parse_result_line_without_commit():
    res = parse_result_line("RES,7,0,999,0,-1,1800,24000,")
    assert res.committed_class == -1 and res.committed_word == ""


def test_parse_key_value_line():
    labels = parse_key_value_line("LABELS,none=,hello=HELLO,thank_you=THANK YOU")
    assert list(labels) == ["none", "hello", "thank_you"]
    assert labels["thank_you"] == "THANK YOU" and labels["none"] == ""
    phrases = parse_key_value_line("LABELS,none=,two_minutes=Two minutes, please,doctor=Call a doctor")
    assert phrases == {"none": "", "two_minutes": "Two minutes, please", "doctor": "Call a doctor"}
