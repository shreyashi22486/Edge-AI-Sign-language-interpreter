"""Laptop side of the serial protocol (see docs/serial_protocol.md and
firmware/app/inc/frame_protocol.h)."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum

MAGIC = b"GTFR"
HEADER_FORMAT = "<BBHHI"            # msg_type, pixel_format, width, height, payload_len
HEADER_LEN = struct.calcsize(HEADER_FORMAT)   # 10
CRC_INIT = 0xFFFF


class MessageType(IntEnum):
    CLASSIFY_FRAME = 0x01
    PREPROCESS_FRAME = 0x02
    GET_INFO = 0x03
    RESET_SMOOTHER = 0x04
    CLASSIFY_LANDMARKS = 0x05      # payload: 42 float32 one-hand features (0 = no hand in view)
    CLASSIFY_TWO_HANDS = 0x06      # payload: 42 one-hand (largest hand) + 87 two-hand float32 features


class PixelFormat(IntEnum):
    GRAY8 = 0
    RGB565 = 1
    INT8_FEATURES = 2              # width = number of features, height = 1
    FLOAT32_FEATURES = 3           # little-endian float32, width = number of features, height = 1


def _build_crc16_table() -> list[int]:
    table = []
    for byte in range(256):
        crc = byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else (crc << 1)
        table.append(crc & 0xFFFF)
    return table


_CRC16_TABLE = _build_crc16_table()


def crc16_ccitt(data: bytes, crc: int = CRC_INIT) -> int:
    """CRC-16/CCITT-FALSE, identical to frame_protocol_crc16()."""
    for byte in data:
        crc = ((crc << 8) & 0xFFFF) ^ _CRC16_TABLE[((crc >> 8) ^ byte) & 0xFF]
    return crc


def build_packet(msg_type: MessageType, pixel_format: PixelFormat = PixelFormat.GRAY8,
                 width: int = 0, height: int = 0, payload: bytes = b"") -> bytes:
    header = struct.pack(HEADER_FORMAT, int(msg_type), int(pixel_format), width, height, len(payload))
    crc = crc16_ccitt(header + payload)
    return MAGIC + header + payload + struct.pack("<H", crc)


def build_landmark_packet(one_hand=None, two_hands=None) -> bytes:
    """Hand-keypoint frame for the STM32 (gesture_app.c, handle_classify_landmarks()).

    one_hand  : features of the largest hand, or None when no hand is in view
    two_hands : two-hand features when two hands are in view, else None
    """
    import numpy as np

    if one_hand is None:
        return build_packet(MessageType.CLASSIFY_LANDMARKS, PixelFormat.FLOAT32_FEATURES, 0, 1)
    parts = [np.asarray(one_hand, dtype="<f4").ravel()]
    msg_type = MessageType.CLASSIFY_LANDMARKS
    if two_hands is not None:
        parts.append(np.asarray(two_hands, dtype="<f4").ravel())
        msg_type = MessageType.CLASSIFY_TWO_HANDS
    payload = np.concatenate(parts).astype("<f4").tobytes()
    return build_packet(msg_type, PixelFormat.FLOAT32_FEATURES, len(payload) // 4, 1, payload)


# ----------------------------------------------------------------------------
# MCU -> laptop lines
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class ClassificationResult:
    """One "RES,..." line: the MCU's verdict for one frame.

    For hand-keypoint frames (0x05 / 0x06) preprocess_us carries the model the
    board used instead: 0 no hand, 1 one-hand model, 2 two-hand model."""
    sequence: int
    class_index: int
    confidence_permille: int
    stable_class: int
    committed_class: int
    preprocess_us: int
    inference_us: int
    committed_word: str

    @property
    def confidence(self) -> float:
        return self.confidence_permille / 1000.0


def parse_result_line(line: str) -> ClassificationResult:
    # The word is the last field and may itself contain spaces (e.g. "THANK YOU").
    fields = line.split(",", 8)
    if fields[0] != "RES" or len(fields) != 9:
        raise ValueError(f"not a RES line: {line!r}")
    return ClassificationResult(
        sequence=int(fields[1]),
        class_index=int(fields[2]),
        confidence_permille=int(fields[3]),
        stable_class=int(fields[4]),
        committed_class=int(fields[5]),
        preprocess_us=int(fields[6]),
        inference_us=int(fields[7]),
        committed_word=fields[8],
    )


def parse_key_value_line(line: str) -> dict[str, str]:
    """Parses "INFO,a=1,b=2" or "LABELS,none=,hello=HELLO" into a dict (keeps order).
    A phrase may itself contain a comma ("Two minutes, please"): a piece without
    "=" belongs to the previous value."""
    result: dict[str, str] = {}
    key = None
    for item in line.split(",")[1:]:
        if "=" not in item and key is not None:
            result[key] += "," + item
            continue
        key, _, value = item.partition("=")
        result[key] = value
    return result
