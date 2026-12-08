"""Connects the website to the real STM32 board (firmware 2.x) when it is plugged in.

With the board connected, every camera frame's hand-keypoint features go to the
NUCLEO-H753ZI over the ST-LINK USB serial port. The board quantises them, runs
both int8 models, decides, smooths, writes the phrase on its 16x2 LCD and
answers with a RES line, and the website shows the board's answer.

Without a board everything keeps working on the laptop (the "On the board" tab
then simulates the LEDs, LCD and timing). In "auto" mode the bridge keeps
looking for the board, so it can be plugged in while the website is open.
"""
from __future__ import annotations

import threading
import time

from gesture_common.config import load_config
from gesture_common.landmark_classifier import (ONE_HAND, TWO_HAND, LandmarkClassifier, firmware_model_tag,
                                                select_model)
from gesture_common.serial_protocol import ClassificationResult, build_landmark_packet
from gesture_host.board_link import BoardError, BoardLink, find_stlink_port

RETRY_PERIOD_S = 3.0


class BoardBridge:
    def __init__(self, port: str | None = "auto", baud_rate: int | None = None) -> None:
        """port: "auto" (find the ST-LINK), a device path, or None / "off" (simulation only)."""
        self.mode = "off" if port in (None, "off") else port
        self.baud_rate = baud_rate or load_config().baud_rate
        self._lock = threading.Lock()
        self._link: BoardLink | None = None
        self._last_try = 0.0
        self.last_error = ""
        self.lcd_report = ""
        self.last_reply = ""
        self.round_trip_ms = 0.0

    # ---- connection -------------------------------------------------------------
    def _connect(self) -> None:
        if self.mode == "off" or self._link is not None:
            return
        now = time.monotonic()
        if now - self._last_try < RETRY_PERIOD_S:
            return
        self._last_try = now
        port = find_stlink_port() if self.mode == "auto" else self.mode
        if port is None:
            self.last_error = "no ST-LINK serial port found"
            return
        try:
            link = BoardLink.open(port, self.baud_rate)
        except (BoardError, OSError) as exc:
            self.last_error = str(exc)
            return
        if link.info.get("landmarks") != "1":
            link.close()
            self.last_error = ("the board runs old firmware without the hand-sign models: "
                               "cd firmware && make && make flash")
            return
        self._link, self.last_error = link, ""
        self.lcd_report = "LCD ok" if link.info.get("lcd") == "ok" else "LCD not detected (see the wiring check)"
        print(f"Board connected on {port}: firmware {link.info.get('fw')}, models {link.info.get('lm_tag')}, "
              f"{self.lcd_report}")

    def _drop(self, error: str) -> None:
        if self._link is not None:
            try:
                self._link.close()
            except OSError:
                pass
        self._link = None
        self.last_error = error
        self._last_try = time.monotonic()
        print(f"Board disconnected: {error}")

    @property
    def connected(self) -> bool:
        return self._link is not None

    # ---- per frame ----------------------------------------------------------------
    def classify(self, one_hand, two_hands) -> ClassificationResult | None:
        """Sends one frame to the board. None if no board (the caller then uses the laptop)."""
        with self._lock:
            self._connect()
            if self._link is None:
                return None
            try:
                t0 = time.perf_counter()
                result = self._link.classify_landmarks(one_hand, two_hands)
                self.round_trip_ms = (time.perf_counter() - t0) * 1000
                self.last_reply = self._link.last_reply
                for event in self._link.poll_events():
                    if event.startswith("LCD,"):
                        self.lcd_report = "LCD ok"
                    elif event.startswith("ERR,LCD,"):
                        self.lcd_report = "LCD wiring problem: " + event[8:]
                return result
            except (BoardError, OSError, ValueError) as exc:
                self._drop(str(exc))
                return None

    @staticmethod
    def packet_for(one_hand, two_hands) -> bytes:
        return build_landmark_packet(one_hand, two_hands)

    # ---- status for the UI ------------------------------------------------------------
    def status(self) -> dict:
        with self._lock:
            self._connect()
            link = self._link
            if link is None:
                return {"connected": False, "mode": self.mode, "error": self.last_error}
            info = link.info
            return {"connected": True, "port": link.port_name, "firmware": info.get("fw"),
                    "cpu_mhz": info.get("cpu_mhz"), "lcd": self.lcd_report, "models": info.get("lm_models"),
                    "model_tag": info.get("lm_tag"), "models_match": info.get("lm_tag") == website_model_tag(),
                    "arena_bytes": [int(info.get("lm_arena_one", 0)), int(info.get("lm_arena_two", 0))]}

    def close(self) -> None:
        with self._lock:
            if self._link is not None:
                self._link.close()
                self._link = None


def website_model_tag() -> str | None:
    """Tag of the int8 models the website would flash (see gt-export-landmarks)."""
    config = load_config()
    paths = [select_model(ONE_HAND, [config.class_ids[i] for i in config.one_hand_indices]),
             select_model(TWO_HAND, [config.class_ids[i] for i in config.two_hand_indices])]
    if None in paths:
        return None
    tflites = [LandmarkClassifier(p).tflite_path for p in paths]
    return firmware_model_tag(*tflites) if all(t.exists() for t in tflites) else None
