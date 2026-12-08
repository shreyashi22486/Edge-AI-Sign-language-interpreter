"""BoardLink against a fake board on a pseudo-terminal (no hardware needed).

The fake board parses the real packet format and answers like gesture_app.c.
"""
from __future__ import annotations

import os
import select
import struct
import threading

import numpy as np
import pytest
import serial

from gesture_common.image_preprocessing import crop_resize_gray
from gesture_common.serial_protocol import HEADER_FORMAT, MAGIC, crc16_ccitt
from gesture_host.board_link import BoardError, BoardLink


class FakeBoard(threading.Thread):
    def __init__(self, fd: int) -> None:
        super().__init__(daemon=True)
        self.fd = fd
        self.sequence = 0
        self.running = True

    def _read(self, n: int) -> bytes:
        data = b""
        while len(data) < n:
            if not self.running:
                raise EOFError
            ready, _, _ = select.select([self.fd], [], [], 0.05)
            if not ready:
                continue
            chunk = os.read(self.fd, n - len(data))
            if not chunk:
                raise EOFError
            data += chunk
        return data

    def _write(self, data: bytes) -> None:
        os.write(self.fd, data)

    def run(self) -> None:
        try:
            self._write(b"noise from boot\nREADY\n")
            while self.running:
                window = b""
                while window != MAGIC:
                    window = (window + self._read(1))[-4:]
                header = self._read(10)
                msg_type, fmt, w, h, n = struct.unpack(HEADER_FORMAT, header)
                payload = self._read(n)
                (crc,) = struct.unpack("<H", self._read(2))
                if crc != crc16_ccitt(header + payload):
                    self._write(b"ERR,CRC,checksum mismatch\n")
                    continue
                if msg_type == 3:
                    self._write(b"INFO,fw=1.0.0,board=NUCLEO-H753ZI,cpu_mhz=480,model=test\n"
                                b"LABELS,none=,hello=HELLO,thank_you=THANK YOU\n")
                elif msg_type == 1:
                    self.sequence += 1
                    word = "THANK YOU" if self.sequence == 2 else ""
                    commit = 2 if word else -1
                    self._write(b"EVT,BUTTON\n" if self.sequence == 1 else b"")
                    self._write(f"RES,{self.sequence},2,876,2,{commit},1500,23000,{word}\n".encode())
                elif msg_type == 2:
                    frame = np.frombuffer(payload, dtype=np.uint8).reshape(h, w)
                    img = crop_resize_gray(frame, 96, 96)
                    self._write(b"IMG,96,96,9216\n" + img.tobytes())
                elif msg_type == 4:
                    self._write(b"OK,RESET\n")
        except (EOFError, OSError):
            pass


@pytest.fixture
def link():
    master, slave = os.openpty()
    board = FakeBoard(master)
    board.start()
    port = serial.Serial(os.ttyname(slave), 115200, timeout=0.05)  # pty: speed irrelevant
    link = BoardLink(port)
    link.request_info()
    yield link
    board.running = False
    board.join(timeout=2)
    port.close()
    os.close(master)


def test_info_and_labels(link):
    assert link.info["board"] == "NUCLEO-H753ZI"
    assert list(link.labels) == ["none", "hello", "thank_you"]
    assert link.labels["thank_you"] == "THANK YOU"


def test_classify_and_events(link):
    frame = np.random.default_rng(0).integers(0, 256, (120, 160), dtype=np.uint8)
    first = link.classify(frame)
    assert first.class_index == 2 and first.committed_class == -1
    assert link.poll_events() == ["BUTTON"]
    second = link.classify(frame)
    assert second.committed_word == "THANK YOU" and second.inference_us == 23000


def test_preprocess_returns_board_image(link):
    frame = np.random.default_rng(1).integers(0, 256, (120, 160), dtype=np.uint8)
    np.testing.assert_array_equal(link.preprocess(frame), crop_resize_gray(frame, 96, 96))


def test_reset_and_error(link):
    link.reset_smoother()
    with pytest.raises(ValueError):
        link.classify(np.zeros((120, 160), dtype=np.float32))


def test_timeout_raises():
    master, slave = os.openpty()
    port = serial.Serial(os.ttyname(slave), 115200, timeout=0.05)  # pty: speed irrelevant
    import gesture_host.board_link as bl

    old = bl.RESPONSE_TIMEOUT_S
    bl.RESPONSE_TIMEOUT_S = 0.3
    try:
        with pytest.raises(BoardError):
            BoardLink(port).request_info()
    finally:
        bl.RESPONSE_TIMEOUT_S = old
        port.close()
        os.close(master)


def test_firmware2_info_landmarks_and_lcd_events(firmware_sim_build):
    """Firmware 2.x: two INFO lines are merged, landmark frames go out as float32,
    and an LCD wiring report is an event, not an error."""
    from fake_board import FirmwareFakeBoard

    master, slave = os.openpty()
    board = FirmwareFakeBoard(master, firmware_sim_build / "landmark_inference_sim", lcd_ok=False)
    board.start()
    port = serial.Serial(os.ttyname(slave), 115200, timeout=0.05)
    try:
        link = BoardLink(port)
        info = link.request_info()
        assert info["model"] == "PLACEHOLDER" and info["landmarks"] == "1" and info["lcd"] == "missing"
        assert info["lm_tag"] == board.tag and len(link.labels) == 25
        assert link.labels["two_minutes"] == "Two minutes, please"
        board.pending = b"EVT,BUTTON\nERR,LCD,data lines do not read back,DB5(LCD pin 12)->CN11 pin 2\n"
        none = link.classify_landmarks(None)                               # B1 pressed: LCD re-checked
        assert link.poll_events() == ["BUTTON", "ERR,LCD,data lines do not read back,DB5(LCD pin 12)->CN11 pin 2"]
        assert none.class_index == 0 and none.preprocess_us == 0          # model 0: no hand
        result = link.classify_landmarks(np.zeros(42, np.float32))
        assert result.preprocess_us == 1 and link.last_reply.startswith("RES,2,")
        assert board.frames == [(5, 0), (5, 42)]
    finally:
        board.stop()
        port.close()
        os.close(master)
