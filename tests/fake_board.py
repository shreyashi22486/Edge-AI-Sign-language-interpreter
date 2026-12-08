"""A stand-in for the NUCLEO-H753ZI running firmware 2.x, on a pseudo-terminal.

It speaks the real packet format and answers hand-keypoint frames (0x05 / 0x06)
with the *firmware's own* classifier code: tests/firmware_sim/landmark_inference_sim
(landmark_classifier.cc + TFLite Micro compiled for the PC), plus the smoother
(Python mirror of gesture_smoother.c, checked against the C code in
test_firmware_parity.py). So the website can be tested end to end without hardware.
"""
from __future__ import annotations

import os
import select
import struct
import subprocess
import threading

import numpy as np

from gesture_common.config import load_config
from gesture_common.gesture_smoother import GestureSmoother
from gesture_common.serial_protocol import HEADER_FORMAT, MAGIC, crc16_ccitt


class FirmwareFakeBoard(threading.Thread):
    def __init__(self, fd: int, sim_binary, lcd_ok: bool = True) -> None:
        super().__init__(daemon=True)
        self.fd = fd
        self.running = True
        self.sequence = 0
        self.lcd_ok = lcd_ok
        self.config = load_config()
        s = self.config.web_smoothing
        self.smoother = GestureSmoother(s.window_size, s.min_votes, s.min_confidence_permille,
                                        self.config.none_index)
        self.sim = subprocess.Popen([str(sim_binary), "decide"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.tag = self.sim.stdout.readline().decode().split()[3]
        self.lcd_rows = ["", ""]
        self.frames: list[tuple[int, int]] = []          # (msg_type, feature count) received
        self.pending = b""                                # unsolicited lines sent before the next reply

    # ---- byte I/O ----------------------------------------------------------------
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

    # ---- firmware behaviour ----------------------------------------------------------
    def _decide(self, one: np.ndarray, two: np.ndarray | None) -> tuple[int, int, int]:
        self.sim.stdin.write(bytes([two is not None]) + one.astype("<f4").tobytes() +
                             (two.astype("<f4").tobytes() if two is not None else b""))
        self.sim.stdin.flush()
        cls, pm, model = map(int, self.sim.stdout.readline().split())
        return cls, pm, model

    def _info(self) -> bytes:
        labels = ",".join(f"{c.id}={c.word}" for c in self.config.classes)
        return (b"INFO,fw=2.0.0,board=NUCLEO-H753ZI,cpu_mhz=480,clock=HSE,input=96x96,classes=25,model=PLACEHOLDER\n"
                + f"INFO,landmarks=1,lm_tag={self.tag},lm_models=base,lm_arena_one=5760,lm_arena_two=5632,"
                  f"lm_smoothing=8/6/750,lcd={'ok' if self.lcd_ok else 'missing'}\n".encode()
                + f"LABELS,{labels}\n".encode())

    def run(self) -> None:
        try:
            self._write(b"\nBOOT,Gesture Translator firmware 2.0.0\n" +
                        (b"LCD,OK\n" if self.lcd_ok else b"ERR,LCD,no reply from the LCD\n") + b"READY\n")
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
                elif msg_type == 3:
                    self._write(self._info())
                elif msg_type == 4:
                    self.smoother.reset()
                    self._write(b"OK,RESET\n")
                elif msg_type in (5, 6) and fmt == 3:
                    self.frames.append((msg_type, w))
                    feats = np.frombuffer(payload, dtype="<f4")
                    if w == 0:
                        cls, pm, model = self.config.none_index, 1000, 0
                    else:
                        cls, pm, model = self._decide(feats[:42], feats[42:] if msg_type == 6 else None)
                    result = self.smoother.update(cls, pm)
                    self.sequence += 1
                    word = self.config.classes[result.committed_class].word if result.committed_class >= 0 else ""
                    if word:
                        self.lcd_rows[0] = word
                    self._write(self.pending)
                    self.pending = b""
                    self._write(f"RES,{self.sequence},{cls},{pm},{result.stable_class},{result.committed_class},"
                                f"{model},150,{word}\n".encode())
                else:
                    self._write(b"ERR,HEADER,unknown message type\n")
        except (EOFError, OSError):
            pass
        finally:
            self.sim.kill()

    def stop(self) -> None:
        self.running = False
        self.join(timeout=2)
