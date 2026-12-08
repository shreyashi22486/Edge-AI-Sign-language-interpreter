"""Laptop webcam capture (mirrored, like looking into a mirror)."""
from __future__ import annotations

import platform

import cv2
import numpy as np


class CameraError(RuntimeError):
    pass


class CameraSource:
    def __init__(self, index: int = 0, width: int = 640, height: int = 480, mirror: bool = True) -> None:
        backend = cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else cv2.CAP_ANY
        self._capture = cv2.VideoCapture(index, backend)
        if not self._capture.isOpened():
            raise CameraError(
                f"Cannot open camera {index}. On macOS allow camera access for your terminal app in "
                "System Settings > Privacy & Security > Camera, then restart the terminal.")
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.mirror = mirror

    def read(self) -> np.ndarray:
        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise CameraError("camera returned no frame")
        return cv2.flip(frame, 1) if self.mirror else frame

    def close(self) -> None:
        self._capture.release()

    def __enter__(self) -> "CameraSource":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
