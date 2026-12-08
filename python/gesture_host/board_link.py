"""Serial link to the STM32 (NUCLEO-H753ZI over the ST-LINK Virtual COM Port)."""
from __future__ import annotations

import time
from typing import Optional

import numpy as np
import serial
from serial.tools import list_ports

from gesture_common.serial_protocol import (ClassificationResult, MessageType, PixelFormat, build_landmark_packet,
                                            build_packet, parse_key_value_line, parse_result_line)

ST_VENDOR_ID = 0x0483
RESPONSE_TIMEOUT_S = 3.0


class BoardError(RuntimeError):
    pass


def find_stlink_port() -> Optional[str]:
    """Returns the serial device of the first ST-LINK Virtual COM Port found."""
    candidates = [p for p in list_ports.comports() if p.vid == ST_VENDOR_ID]
    if not candidates:
        candidates = [p for p in list_ports.comports()
                      if "STLink" in (p.description or "") or "STM" in (p.manufacturer or "")]
    if not candidates:
        return None
    # On macOS prefer the call-out device (cu.*) over tty.*
    candidates.sort(key=lambda p: (not p.device.startswith("/dev/cu."), p.device))
    return candidates[0].device


class BoardLink:
    """Request/response client for the firmware's serial protocol."""

    def __init__(self, serial_port: serial.SerialBase) -> None:
        self._serial = serial_port
        self.port_name = getattr(serial_port, "port", "") or ""
        self.info: dict[str, str] = {}
        self.labels: dict[str, str] = {}
        self._events: list[str] = []
        self.log: list[str] = []
        self.last_reply = ""

    # ---- construction --------------------------------------------------------
    @classmethod
    def open(cls, port: Optional[str], baud_rate: int) -> "BoardLink":
        port = port or find_stlink_port()
        if port is None:
            raise BoardError("No ST-LINK serial port found. Is the Nucleo plugged in (USB on the ST-LINK side)?"
                             " Use --port to choose one; list ports with: python -m serial.tools.list_ports")
        link = cls(serial.Serial(port, baud_rate, timeout=0.05, write_timeout=2.0))
        time.sleep(0.1)
        link._serial.reset_input_buffer()
        link.request_info()
        return link

    def close(self) -> None:
        self._serial.close()

    # ---- requests ------------------------------------------------------------
    def request_info(self) -> dict[str, str]:
        self._serial.write(build_packet(MessageType.GET_INFO))
        self.info = parse_key_value_line(self._wait_for("INFO"))
        while True:                                   # firmware 2.x sends a second INFO line
            line = self._wait_for(("INFO", "LABELS"))
            if line.startswith("LABELS,"):
                break
            self.info.update(parse_key_value_line(line))
        self.labels = parse_key_value_line(line)
        if "PLACEHOLDER" in self.info.get("model", ""):
            print("WARNING: the board runs the untrained placeholder model. Train + export + flash a real one.")
        return self.info

    def classify(self, camera_frame_gray: np.ndarray) -> ClassificationResult:
        self._send_frame(MessageType.CLASSIFY_FRAME, camera_frame_gray)
        return parse_result_line(self._wait_for("RES"))

    def classify_rgb565(self, rgb565_payload: bytes, width: int, height: int) -> ClassificationResult:
        self._serial.write(build_packet(MessageType.CLASSIFY_FRAME, PixelFormat.RGB565, width, height,
                                        rgb565_payload))
        return parse_result_line(self._wait_for("RES"))

    def classify_landmarks(self, one_hand=None, two_hands=None) -> ClassificationResult:
        """Hand-keypoint frame (firmware 2.x): the board quantises, runs its two
        models, decides, smooths and updates the LCD. For these frames the RES
        field preprocess_us holds the model used (0 none, 1 one-hand, 2 two-hand)."""
        self._serial.write(build_landmark_packet(one_hand, two_hands))
        self.last_reply = self._wait_for("RES")
        return parse_result_line(self.last_reply)

    def preprocess(self, camera_frame_gray: np.ndarray) -> np.ndarray:
        """Has the STM32 crop+resize the frame and returns its model-input image."""
        self._send_frame(MessageType.PREPROCESS_FRAME, camera_frame_gray)
        _, w, h, n = self._wait_for("IMG").split(",")
        data = self._read_exact(int(n))
        return np.frombuffer(data, dtype=np.uint8).reshape(int(h), int(w))

    def reset_smoother(self) -> None:
        self._serial.write(build_packet(MessageType.RESET_SMOOTHER))
        self._wait_for("OK")

    def poll_events(self) -> list[str]:
        """Board events (e.g. "BUTTON") received so far; also drains idle input."""
        while self._serial.in_waiting:
            self._handle_unsolicited(self._readline(time.monotonic() + 0.2))
        events, self._events = self._events, []
        return events

    # ---- internals -----------------------------------------------------------
    def _send_frame(self, msg_type: MessageType, frame_gray: np.ndarray) -> None:
        if frame_gray.dtype != np.uint8 or frame_gray.ndim != 2:
            raise ValueError("expected a uint8 grayscale camera frame")
        h, w = frame_gray.shape
        self._serial.write(build_packet(msg_type, PixelFormat.GRAY8, w, h, frame_gray.tobytes()))

    def _readline(self, deadline: float) -> Optional[str]:
        buffer = bytearray()
        while time.monotonic() < deadline:
            chunk = self._serial.readline()
            if chunk:
                buffer += chunk
                if buffer.endswith(b"\n"):
                    return buffer.decode("ascii", errors="replace").strip()
        return None

    def _read_exact(self, count: int) -> bytes:
        deadline = time.monotonic() + RESPONSE_TIMEOUT_S
        data = bytearray()
        while len(data) < count and time.monotonic() < deadline:
            data += self._serial.read(count - len(data))
        if len(data) != count:
            raise BoardError(f"timeout: got {len(data)}/{count} image bytes")
        return bytes(data)

    def _handle_unsolicited(self, line: Optional[str]) -> None:
        if not line:
            return
        if line.startswith("EVT,"):
            self._events.append(line[4:])
        elif line.startswith(("LCD,", "ERR,LCD,")):              # LCD self-test result (boot / button B1)
            self._events.append(line)
            self.log.append(line)
        else:
            self.log.append(line)
            self.log = self.log[-50:]

    def _wait_for(self, prefix: str | tuple[str, ...]) -> str:
        prefixes = tuple(p + "," for p in ((prefix,) if isinstance(prefix, str) else prefix))
        deadline = time.monotonic() + RESPONSE_TIMEOUT_S
        while True:
            line = self._readline(deadline)
            if line is None:
                raise BoardError(f"timeout waiting for {prefix} from the board "
                                 "(wrong port/baud rate, or firmware not running?)")
            if line.startswith(prefixes):
                return line
            if line.startswith("ERR,") and not line.startswith("ERR,LCD,"):
                raise BoardError(f"board reported {line}")
            self._handle_unsolicited(line)
