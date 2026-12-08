"""Landmark features + NumPy classifier."""
from __future__ import annotations

import numpy as np
import pytest

from gesture_common.config import MODELS_DIR
from gesture_common.landmark_features import (FEATURE_SIZE, TWO_HAND_FEATURE_SIZE, augment_landmarks,
                                              augment_two_hands, normalize_landmarks, normalize_two_hands)


def random_hand(rng) -> np.ndarray:
    return rng.uniform(100, 400, (21, 2)).astype(np.float32)


def test_normalisation_is_translation_and_scale_invariant():
    rng = np.random.default_rng(0)
    hand = random_hand(rng)
    base = normalize_landmarks(hand)
    assert base.shape == (FEATURE_SIZE,)
    np.testing.assert_allclose(normalize_landmarks(hand + [37.0, -12.0]), base, atol=1e-5)
    np.testing.assert_allclose(normalize_landmarks(hand * 2.5), base, atol=1e-5)
    assert np.abs(base).max() <= 1.0 + 1e-6
    np.testing.assert_allclose(base[:2], 0.0)          # wrist at the origin


def test_normalisation_keeps_orientation():
    rng = np.random.default_rng(1)
    hand = random_hand(rng)
    upside_down = hand.copy()
    upside_down[:, 1] *= -1
    assert not np.allclose(normalize_landmarks(hand), normalize_landmarks(upside_down))


def test_batch_matches_single():
    rng = np.random.default_rng(2)
    hands = np.stack([random_hand(rng) for _ in range(5)])
    batch = normalize_landmarks(hands)
    for i in range(5):
        np.testing.assert_allclose(batch[i], normalize_landmarks(hands[i]), atol=1e-6)


def test_augmentation_shapes_and_range():
    rng = np.random.default_rng(3)
    hands = np.stack([random_hand(rng) for _ in range(64)])
    out = augment_landmarks(hands, rng)
    assert out.shape == hands.shape and np.isfinite(out).all()
    assert np.abs(normalize_landmarks(out)).max() <= 1.0 + 1e-6


def test_two_hand_features_ignore_hand_order_position_and_scale():
    rng = np.random.default_rng(5)
    pair = np.stack([random_hand(rng), random_hand(rng) + [300.0, 0.0]])
    base = normalize_two_hands(pair)
    assert base.shape == (TWO_HAND_FEATURE_SIZE,)
    np.testing.assert_allclose(normalize_two_hands(pair[::-1]), base, atol=1e-5)      # order of detection
    np.testing.assert_allclose(normalize_two_hands(pair + [50.0, 20.0]), base, atol=1e-5)
    np.testing.assert_allclose(normalize_two_hands(pair * 1.7), base, atol=1e-4)
    out = augment_two_hands(pair[None], rng)
    assert out.shape == (1, 2, 21, 2) and np.isfinite(out).all()


@pytest.mark.parametrize("name,feature_size", [("landmark_classifier", FEATURE_SIZE),
                                               ("two_hand_classifier", TWO_HAND_FEATURE_SIZE)])
def test_numpy_classifier_matches_keras(name, feature_size):
    keras_path = MODELS_DIR / f"{name}.keras"
    npz_path = MODELS_DIR / f"{name}.npz"
    if not keras_path.exists() or not npz_path.exists():
        pytest.skip("model not trained")
    keras = pytest.importorskip("keras")
    from gesture_common.landmark_classifier import LandmarkClassifier

    rng = np.random.default_rng(4)
    feats = rng.uniform(-1, 1, (32, feature_size)).astype(np.float32)
    expected = keras.models.load_model(keras_path).predict(feats, verbose=0)
    actual = LandmarkClassifier(npz_path).predict_features(feats)
    np.testing.assert_allclose(actual, expected, atol=1e-5)
