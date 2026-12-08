"""Hand-landmark features: 21 MediaPipe keypoints -> 42 normalised numbers.

The classifier sees *hand shape*, not pixels, so it does not care about the
background, lighting, skin tone or where the hand is in the frame.

Normalisation (simple enough to run on the STM32 later):
  1. points in pixel-proportional units (x * image_width, y * image_height)
  2. translate so the wrist (point 0) is the origin
  3. divide by the largest wrist-to-point distance  -> values in [-1, 1]
Orientation is deliberately kept: thumbs-up and thumbs-down differ only by it.
"""
from __future__ import annotations

import numpy as np

NUM_LANDMARKS = 21
FEATURE_SIZE = NUM_LANDMARKS * 2

# MediaPipe hand skeleton (pairs of landmark indices), used for drawing.
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # little finger + palm
)


def normalize_landmarks(points: np.ndarray) -> np.ndarray:
    """points: [..., 21, 2] pixel-proportional coordinates -> [..., 42] features (float32)."""
    pts = np.asarray(points, dtype=np.float32)
    centred = pts - pts[..., :1, :]
    scale = np.linalg.norm(centred, axis=-1).max(axis=-1, keepdims=True)[..., None]
    scale = np.where(scale < 1e-6, 1.0, scale)
    return (centred / scale).reshape(*pts.shape[:-2], FEATURE_SIZE).astype(np.float32)


def augment_landmarks(points: np.ndarray, rng: np.random.Generator,
                      max_rotation_deg: float = 18.0, aspect_jitter: float = 0.15,
                      noise: float = 0.012, flip_probability: float = 0.5) -> np.ndarray:
    """Random rotation about the wrist, aspect-ratio jitter, left/right mirror and
    small per-point noise. points: [N, 21, 2] -> [N, 21, 2]."""
    pts = np.asarray(points, dtype=np.float32)
    n = pts.shape[0]
    centred = pts - pts[:, :1, :]
    scale = np.linalg.norm(centred, axis=-1).max(axis=-1)[:, None, None]
    scale = np.where(scale < 1e-6, 1.0, scale)
    centred = centred / scale

    angle = np.deg2rad(np.clip(rng.normal(0, max_rotation_deg / 2, n), -max_rotation_deg, max_rotation_deg))
    cos, sin = np.cos(angle)[:, None], np.sin(angle)[:, None]
    x, y = centred[..., 0], centred[..., 1]
    x, y = x * cos - y * sin, x * sin + y * cos

    x = x * np.exp(rng.uniform(-aspect_jitter, aspect_jitter, (n, 1)))   # unknown camera aspect
    flip = rng.random(n) < flip_probability                               # left <-> right hand
    x = np.where(flip[:, None], -x, x)

    out = np.stack([x, y], axis=-1)
    return (out + rng.normal(0, noise, out.shape)).astype(np.float32)


# ----------------------------------------------------------------------------
# Two-hand signs (namaste, heart, time-out, X)
# ----------------------------------------------------------------------------
# Features: both hands' shapes (42 + 42, ordered left-to-right in the image)
# + where the second wrist is relative to the first, in units of the first
# hand's size (2) + log of the size ratio (1)  -> 87 numbers.
TWO_HAND_FEATURE_SIZE = 2 * FEATURE_SIZE + 3


def normalize_two_hands(hands: np.ndarray) -> np.ndarray:
    """hands: [..., 2, 21, 2] pixel-proportional -> [..., 87] features (float32)."""
    h = np.asarray(hands, dtype=np.float32)
    swap = h[..., 1, 0, 0] < h[..., 0, 0, 0]                       # order by wrist x
    first = np.where(swap[..., None, None], h[..., 1, :, :], h[..., 0, :, :])
    second = np.where(swap[..., None, None], h[..., 0, :, :], h[..., 1, :, :])

    def size(p):
        s = np.linalg.norm(p - p[..., :1, :], axis=-1).max(axis=-1)
        return np.where(s < 1e-6, 1.0, s)

    s1, s2 = size(first), size(second)
    offset = (second[..., 0, :] - first[..., 0, :]) / s1[..., None]
    ratio = np.log(s2 / s1)[..., None]
    return np.concatenate([normalize_landmarks(first), normalize_landmarks(second), offset, ratio],
                          axis=-1).astype(np.float32)


def augment_two_hands(hands: np.ndarray, rng: np.random.Generator, max_rotation_deg: float = 15.0,
                      aspect_jitter: float = 0.15, noise: float = 0.012) -> np.ndarray:
    """Same random rotation / aspect / mirror for both hands. hands: [N, 2, 21, 2]."""
    h = np.asarray(hands, dtype=np.float32)
    n = h.shape[0]
    pts = h.reshape(n, 42, 2)
    centre = pts.mean(axis=1, keepdims=True)
    scale = np.linalg.norm(pts - centre, axis=-1).max(axis=-1)[:, None, None]
    pts = (pts - centre) / np.where(scale < 1e-6, 1.0, scale)

    angle = np.deg2rad(np.clip(rng.normal(0, max_rotation_deg / 2, n), -max_rotation_deg, max_rotation_deg))
    cos, sin = np.cos(angle)[:, None], np.sin(angle)[:, None]
    x, y = pts[..., 0], pts[..., 1]
    x, y = x * cos - y * sin, x * sin + y * cos
    x = x * np.exp(rng.uniform(-aspect_jitter, aspect_jitter, (n, 1)))
    x = np.where((rng.random(n) < 0.5)[:, None], -x, x)
    out = np.stack([x, y], axis=-1) + rng.normal(0, noise / 2, (n, 42, 2))
    return out.reshape(n, 2, 21, 2).astype(np.float32)
