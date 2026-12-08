"""The gesture CNN: a compact Conv -> (depthwise-separable Conv + Pool) x N -> FC -> Softmax
network sized for an STM32H7 (about 40k parameters, int8 weights ~ 60 KB)."""
from __future__ import annotations

import keras
from keras import layers

# Faster-adapting BatchNorm statistics: with small datasets (a few hundred steps)
# the Keras default momentum of 0.99 leaves inference statistics unconverged.
BN_MOMENTUM = 0.9


def _conv_bn_relu(x, filters: int, kernel_size: int = 3, strides: int = 1, name: str = ""):
    x = layers.Conv2D(filters, kernel_size, strides=strides, padding="same", use_bias=False, name=f"{name}_conv")(x)
    x = layers.BatchNormalization(momentum=BN_MOMENTUM, name=f"{name}_bn")(x)
    return layers.ReLU(name=f"{name}_relu")(x)


def _separable_block(x, filters: int, name: str):
    x = layers.DepthwiseConv2D(3, padding="same", use_bias=False, name=f"{name}_dw")(x)
    x = layers.BatchNormalization(momentum=BN_MOMENTUM, name=f"{name}_dw_bn")(x)
    x = layers.ReLU(name=f"{name}_dw_relu")(x)
    return _conv_bn_relu(x, filters, kernel_size=1, name=f"{name}_pw")


def build_gesture_cnn(input_height: int, input_width: int, num_classes: int,
                      width_multiplier: float = 1.0, dropout: float = 0.3) -> keras.Model:
    """Input: [H, W, 1] float in [0, 1]. Output: softmax over num_classes."""
    def width(n: int) -> int:
        return max(8, int(n * width_multiplier))

    inputs = keras.Input(shape=(input_height, input_width, 1), name="image")
    x = _conv_bn_relu(inputs, width(16), strides=2, name="stem")          # 48x48
    x = _separable_block(x, width(32), name="block1")
    x = layers.MaxPooling2D(name="pool1")(x)                               # 24x24
    x = _separable_block(x, width(64), name="block2")
    x = layers.MaxPooling2D(name="pool2")(x)                               # 12x12
    x = _separable_block(x, width(128), name="block3")
    x = layers.MaxPooling2D(name="pool3")(x)                               # 6x6
    x = _separable_block(x, width(128), name="block4")
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="classifier")(x)
    return keras.Model(inputs, outputs, name="gesture_cnn")
