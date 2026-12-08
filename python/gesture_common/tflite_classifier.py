"""Runs an int8 .tflite gesture model on the laptop exactly the way the STM32 does
(same uint8 -> int8 lookup table, same output de-quantisation)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .image_preprocessing import build_int8_lut


def _make_interpreter(model_path: Path):
    """Uses the *reference* int8 kernels: they are bit-exact with TFLite Micro /
    CMSIS-NN on the STM32, whereas the default XNNPACK delegate rounds differently."""
    try:  # lightweight runtime, if installed
        from ai_edge_litert import interpreter as litert  # type: ignore
        return litert.Interpreter(model_path=str(model_path),
                                  experimental_op_resolver_type=litert.OpResolverType.BUILTIN_REF)
    except ImportError:
        import warnings

        import tensorflow as tf  # noqa: WPS433
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return tf.lite.Interpreter(
                model_path=str(model_path),
                experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)


class Int8TfliteClassifier:
    def __init__(self, model_path: Path | str) -> None:
        self.model_path = Path(model_path)
        self._interpreter = _make_interpreter(self.model_path)
        self._interpreter.allocate_tensors()
        self._input = self._interpreter.get_input_details()[0]
        self._output = self._interpreter.get_output_details()[0]

        if self._input["dtype"] != np.int8:
            raise ValueError(f"{self.model_path}: model input must be int8 (got {self._input['dtype']})")
        shape = self._input["shape"]
        if len(shape) != 4 or shape[0] != 1 or shape[3] != 1:
            raise ValueError(f"{self.model_path}: model input must be [1,H,W,1] (got {shape})")

        self.input_height = int(shape[1])
        self.input_width = int(shape[2])
        self.num_classes = int(np.prod(self._output["shape"]))
        scale, zero_point = self._input["quantization"]
        self.input_scale = float(scale)
        self.input_zero_point = int(zero_point)
        self._lut = build_int8_lut(self.input_scale, self.input_zero_point)

    def predict_probabilities(self, gray_image: np.ndarray) -> np.ndarray:
        """gray_image: uint8 [H, W] already pre-processed to the model input size."""
        tensor = self._lut[gray_image].reshape(1, self.input_height, self.input_width, 1)
        self._interpreter.set_tensor(self._input["index"], tensor)
        self._interpreter.invoke()
        raw = self._interpreter.get_tensor(self._output["index"]).reshape(-1)
        if self._output["dtype"] == np.int8:
            scale, zero_point = self._output["quantization"]
            # float32 maths, like gesture_classifier_run() on the MCU
            return (raw.astype(np.int32) - int(zero_point)).astype(np.float32) * np.float32(scale)
        return raw.astype(np.float32)

    def predict(self, gray_image: np.ndarray) -> tuple[int, int]:
        """Returns (class_index, confidence_permille) like gesture_classifier_run()."""
        probabilities = self.predict_probabilities(gray_image)
        index = int(np.argmax(probabilities))
        # C roundf(): round half away from zero, in float32
        scaled = probabilities[index] * np.float32(1000.0)
        permille = int(np.clip(np.floor(np.abs(scaled) + np.float32(0.5)) * np.sign(scaled), 0, 1000))
        return index, permille
