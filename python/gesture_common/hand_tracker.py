"""MediaPipe hand-landmark detection (runs on the laptop CPU, ~10 ms per frame)."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import MODELS_DIR

HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/latest/hand_landmarker.task")


@dataclass(frozen=True)
class HandObservation:
    points_px: np.ndarray      # [21, 2] pixel coordinates (feature input)
    points_norm: np.ndarray    # [21, 2] in [0, 1] of the image (for drawing)
    handedness: str            # "Left" / "Right" as seen by the camera
    score: float


class HandTracker:
    """Wraps mediapipe.tasks HandLandmarker in VIDEO mode (uses tracking between frames)."""

    def __init__(self, model_path: Path = HAND_MODEL_PATH, num_hands: int = 1,
                 min_detection_confidence: float = 0.5) -> None:
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core import base_options

        if not Path(model_path).exists():
            raise FileNotFoundError(f"{model_path} missing. Download it with:\n  curl -L -o {model_path} "
                                    f"{HAND_MODEL_URL}")
        options = vision.HandLandmarkerOptions(
            base_options=base_options.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def detect_all(self, frame_rgb: np.ndarray) -> list[HandObservation]:
        """frame_rgb: [H, W, 3] uint8 RGB. Returns every detected hand."""
        import mediapipe as mp

        timestamp_ms = max(int(time.monotonic() * 1000), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))
        result = self._landmarker.detect_for_video(image, timestamp_ms)

        h, w = frame_rgb.shape[:2]
        hands = []
        for i, landmarks in enumerate(result.hand_landmarks):
            norm = np.array([[p.x, p.y] for p in landmarks], dtype=np.float32)
            category = result.handedness[i][0] if result.handedness else None
            hands.append(HandObservation(points_px=norm * np.array([w, h], dtype=np.float32), points_norm=norm,
                                         handedness=category.category_name if category else "",
                                         score=float(category.score) if category else 1.0))
        return hands

    def detect(self, frame_rgb: np.ndarray) -> HandObservation | None:
        """Returns the largest detected hand (the one signing) or None."""
        hands = self.detect_all(frame_rgb)
        if not hands:
            return None
        return max(hands, key=lambda o: float(np.ptp(o.points_px[:, 0]) * np.ptp(o.points_px[:, 1])))

    def close(self) -> None:
        self._landmarker.close()
