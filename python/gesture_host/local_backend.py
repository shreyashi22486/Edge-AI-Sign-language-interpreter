"""Laptop-only simulation of the board (no hardware needed).

Runs the bit-identical Python port of the firmware pipeline: same crop/resize,
same int8 model, same smoother, same word table. Useful to try a freshly
trained model before flashing it, or to develop without the Nucleo.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from gesture_common.config import GestureConfig
from gesture_common.gesture_smoother import GestureSmoother
from gesture_common.image_preprocessing import crop_resize_gray
from gesture_common.serial_protocol import ClassificationResult
from gesture_common.tflite_classifier import Int8TfliteClassifier


class LocalBackend:
    def __init__(self, model_path: Path, config: GestureConfig) -> None:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._classifier = Int8TfliteClassifier(model_path)
        if self._classifier.num_classes != config.num_classes:
            raise ValueError("model class count does not match gesture_config.json")
        self._config = config
        s = config.smoothing
        self._smoother = GestureSmoother(s.window_size, s.min_votes, s.min_confidence_permille, config.none_index)
        self._sequence = 0
        self.info = {"board": "laptop simulation", "model": model_path.name,
                     "input": f"{self._classifier.input_width}x{self._classifier.input_height}"}

    def classify(self, camera_frame_gray: np.ndarray) -> ClassificationResult:
        t0 = time.perf_counter()
        model_input = crop_resize_gray(camera_frame_gray, self._classifier.input_width,
                                       self._classifier.input_height)
        t1 = time.perf_counter()
        class_index, permille = self._classifier.predict(model_input)
        t2 = time.perf_counter()
        smoothed = self._smoother.update(class_index, permille)
        self._sequence += 1
        word = self._config.words[smoothed.committed_class] if smoothed.committed_class >= 0 else ""
        return ClassificationResult(self._sequence, class_index, permille, smoothed.stable_class,
                                    smoothed.committed_class, int((t1 - t0) * 1e6), int((t2 - t1) * 1e6), word)

    def reset_smoother(self) -> None:
        self._smoother.reset()

    def poll_events(self) -> list[str]:
        return []

    def close(self) -> None:
        pass
