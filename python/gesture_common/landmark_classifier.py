"""Runs the trained landmark MLPs with plain NumPy (no TensorFlow needed at runtime).

Weights are exported by gesture_ml/train_landmark_model.py as .npz files with
arrays w0, b0, w1, b1, ... (Dense layers, ReLU between them, softmax at the end),
the class ids of the outputs and a JSON metadata string (accuracy, int8
quantisation parameters, multiply-accumulate count).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import MODELS_DIR
from .landmark_features import FEATURE_SIZE, normalize_landmarks, normalize_two_hands

ONE_HAND, TWO_HAND = "landmark_classifier", "two_hand_classifier"
BASE_MODEL_PATH = MODELS_DIR / f"{ONE_HAND}.npz"
PERSONAL_MODEL_PATH = MODELS_DIR / f"{ONE_HAND}_personal.npz"
TWO_HAND_BASE_PATH = MODELS_DIR / f"{TWO_HAND}.npz"


def active_model_path(name: str = ONE_HAND) -> Path:
    """The personalised model if it exists, else the base (HaGRID) model."""
    personal = MODELS_DIR / f"{name}_personal.npz"
    return personal if personal.exists() else MODELS_DIR / f"{name}.npz"


@dataclass
class ForwardTrace:
    features: np.ndarray            # model input (float)
    activations: list[np.ndarray]   # hidden layers after ReLU
    probabilities: np.ndarray


class LandmarkClassifier:
    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path else active_model_path()
        data = np.load(self.path, allow_pickle=False)
        n_layers = len([k for k in data.files if k.startswith("w")])
        self._layers = [(data[f"w{i}"].astype(np.float32), data[f"b{i}"].astype(np.float32))
                        for i in range(n_layers)]
        self.class_ids = [str(c) for c in data["class_ids"]]
        self.metadata = json.loads(str(data["metadata"])) if "metadata" in data.files else {}

    @property
    def num_classes(self) -> int:
        return len(self.class_ids)

    @property
    def input_size(self) -> int:
        return self._layers[0][0].shape[0]

    @property
    def layer_sizes(self) -> list[int]:
        return [self.input_size] + [w.shape[1] for w, _ in self._layers]

    @property
    def is_two_hand(self) -> bool:
        return self.input_size != FEATURE_SIZE

    def trace(self, features: np.ndarray) -> ForwardTrace:
        """One sample, keeping every hidden activation (for the board visualisation)."""
        x = np.asarray(features, dtype=np.float32).reshape(1, -1)
        activations = []
        for i, (w, b) in enumerate(self._layers):
            x = x @ w + b
            if i < len(self._layers) - 1:
                x = np.maximum(x, 0.0)
                activations.append(x[0].copy())
        e = np.exp(x - x.max())
        return ForwardTrace(np.asarray(features, dtype=np.float32), activations, (e / e.sum())[0])

    def predict_features(self, features: np.ndarray) -> np.ndarray:
        """features [N, input_size] -> probabilities [N, num_classes]."""
        x = np.atleast_2d(features).astype(np.float32)
        for i, (w, b) in enumerate(self._layers):
            x = x @ w + b
            if i < len(self._layers) - 1:
                x = np.maximum(x, 0.0)
        x = x - x.max(axis=1, keepdims=True)
        e = np.exp(x)
        return e / e.sum(axis=1, keepdims=True)

    def features_for(self, points_px: np.ndarray) -> np.ndarray:
        """[21, 2] one hand or [2, 21, 2] two hands -> model input features."""
        return normalize_two_hands(points_px) if self.is_two_hand else normalize_landmarks(points_px)

    def predict_points(self, points_px: np.ndarray) -> np.ndarray:
        """[21, 2] (one-hand model) or [2, 21, 2] (two-hand model) -> probabilities."""
        return self.predict_features(self.features_for(points_px))[0]

    def quantize_input(self, features: np.ndarray) -> np.ndarray | None:
        """The int8 input tensor the STM32 computes (same float32 maths and
        round-half-away-from-zero as roundf() in landmark_classifier.cc)."""
        scale = self.metadata.get("input_scale")
        if not scale:
            return None
        return quantize_like_firmware(features, scale, self.metadata.get("input_zero_point", 0))

    @property
    def tflite_path(self) -> Path:
        """The int8 model the STM32 runs (exported next to the .npz by the trainer)."""
        return self.path.with_name(f"{self.path.stem}_int8.tflite")


def quantize_like_firmware(features: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    x = (np.asarray(features, dtype=np.float32) / np.float32(scale)).astype(np.float64)
    q = np.sign(x) * np.floor(np.abs(x) + 0.5) + zero_point          # roundf(): half away from zero
    return np.clip(q, -128, 127).astype(np.int8)


def select_model(name: str, expected_class_ids: list[str]) -> Path | None:
    """The model the website uses: personalised if it matches the current
    vocabulary, else the base model (None if neither exists / matches)."""
    for path in (active_model_path(name), MODELS_DIR / f"{name}.npz"):
        if path.exists() and LandmarkClassifier(path).class_ids == expected_class_ids:
            return path
    return None


def firmware_model_tag(*tflite_paths: Path) -> str:
    """8 hex digits identifying the exact int8 models; the board reports the tag
    of the models it was flashed with (INFO ... lm_tag=...)."""
    import zlib
    crc = 0
    for path in tflite_paths:
        crc = zlib.crc32(Path(path).read_bytes(), crc)
    return f"{crc & 0xFFFFFFFF:08x}"
