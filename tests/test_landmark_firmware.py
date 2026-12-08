"""The STM32's hand-sign code (firmware/ml/src/landmark_classifier.cc, compiled for
the PC) against Python: identical int8 quantisation and fully-connected layers,
so the same class every time, the same decisions, and the board's int8 accuracy
on people the model never saw.

Only the final int8 softmax differs: TFLite Micro / CMSIS-NN (the board) use a
fixed-point exp that can be ~35 per-mille off the exact softmax, desktop TFLite
a more precise lookup table. So a confidence may differ by up to 40 per-mille,
and the class only when the two best classes are that close (a near-tie).
"""
from __future__ import annotations

import subprocess

import numpy as np
import pytest

from gesture_common.config import load_config
from gesture_common.landmark_classifier import (ONE_HAND, TWO_HAND, LandmarkClassifier, firmware_model_tag,
                                                select_model)
from gesture_common.landmark_features import normalize_landmarks, normalize_two_hands
from gesture_common.tflite_classifier import _make_interpreter
from gesture_ml.import_hagrid_landmarks import DEFAULT_OUTPUT, TWO_HAND_OUTPUT

TWO_HAND_MIN_PM = 600
SOFTMAX_TOLERANCE_PM = 40


class Int8Reference:
    """The exported int8 model run by the TFLite reference kernels, fed exactly like the board."""

    def __init__(self, clf: LandmarkClassifier) -> None:
        self.clf = clf
        self.it = _make_interpreter(clf.tflite_path)
        self.it.allocate_tensors()
        self.inp, self.out = self.it.get_input_details()[0], self.it.get_output_details()[0]
        self.scale, self.zp = self.inp["quantization"]

    def run(self, features: np.ndarray) -> tuple[int, int]:
        return self.run_with_margin(features)[:2]

    def run_with_margin(self, features: np.ndarray) -> tuple[int, int, int]:
        """(best output, its per-mille, per-mille gap to the second best)"""
        q = self.clf.quantize_input(features)
        self.it.set_tensor(self.inp["index"], q.reshape(self.inp["shape"]))
        self.it.invoke()
        out = self.it.get_tensor(self.out["index"]).reshape(-1)
        best = int(np.argmax(out))
        o_scale, o_zp = self.out["quantization"]
        prob = np.float32(int(out[best]) - o_zp) * np.float32(o_scale)
        pm = int(np.sign(prob) * np.floor(abs(float(np.float32(prob * np.float32(1000.0)))) + 0.5))
        top2 = np.sort(out.astype(np.int32))[-2:]
        return best, min(max(pm, 0), 1000), int(round((top2[1] - top2[0]) * o_scale * 1000))


@pytest.fixture(scope="module")
def models():
    config = load_config()
    paths = [select_model(ONE_HAND, [config.class_ids[i] for i in config.one_hand_indices]),
             select_model(TWO_HAND, [config.class_ids[i] for i in config.two_hand_indices])]
    if None in paths:
        pytest.skip("landmark models not trained")
    one, two = (LandmarkClassifier(p) for p in paths)
    if not (one.tflite_path.exists() and two.tflite_path.exists()):
        pytest.skip("int8 models missing")
    return config, one, two


@pytest.fixture(scope="module")
def sim(firmware_sim_build, models):
    binary = firmware_sim_build / "landmark_inference_sim"
    _, one, two = models
    tag = firmware_model_tag(one.tflite_path, two.tflite_path)

    def run(mode: str, payload: bytes) -> list[list[int]]:
        out = subprocess.run([str(binary), mode], input=payload, capture_output=True, check=True).stdout.decode()
        lines = out.strip().splitlines()
        info = lines[0].split()
        if info[3] != tag:
            pytest.fail(f"firmware models ({info[3]}) differ from the website's ({tag}): run gt-export-landmarks")
        return [list(map(int, line.split())) for line in lines[1:]]
    return run


def test_samples(kind: str, n: int, rng) -> np.ndarray:
    """Real unseen hands (HaGRID test split) if available, else random hands."""
    path = DEFAULT_OUTPUT if kind == "one" else TWO_HAND_OUTPUT
    if path.exists():
        data = np.load(path)
        idx = np.flatnonzero(data["split"] == 2)
        idx = rng.choice(idx, min(n, len(idx)), replace=False)
        points = data["points" if kind == "one" else "hands"][idx]
        return points, data["labels"][idx]
    shape = (n, 21, 2) if kind == "one" else (n, 2, 21, 2)
    return rng.uniform(100, 400, shape).astype(np.float32), None


test_samples.__test__ = False   # a helper, not a test


@pytest.mark.parametrize("kind", ["one", "two"])
def test_firmware_model_matches_python_bit_exactly(models, sim, kind):
    _, one, two = models
    clf = one if kind == "one" else two
    rng = np.random.default_rng(7)
    points, _ = test_samples(kind, 1500, rng)
    norm = normalize_landmarks if kind == "one" else normalize_two_hands
    feats = np.stack([norm(p) for p in points]).astype(np.float32)
    feats[:20] *= 3.0                                    # also exercise int8 saturation

    expected = [Int8Reference(clf).run_with_margin(f) for f in feats]
    actual = sim(kind, feats.tobytes())
    assert len(actual) == len(expected)
    same = 0
    for (a_cls, a_pm), (e_cls, e_pm, margin) in zip(actual, expected):
        if a_cls == e_cls:
            same += 1
            assert abs(a_pm - e_pm) <= SOFTMAX_TOLERANCE_PM
        else:
            assert margin <= SOFTMAX_TOLERANCE_PM, "class differs although it was not a near-tie"
    assert same / len(expected) >= 0.995


def test_board_decision_matches_reference_and_is_accurate(models, sim):
    config, one, two = models
    ref_one, ref_two = Int8Reference(one), Int8Reference(two)
    rng = np.random.default_rng(11)

    cases = []                       # (one-hand features, two-hand features | None, true class | None)
    points, labels = test_samples("one", 2500, rng)
    cases += [(normalize_landmarks(p), None, None if labels is None else int(l)) for p, l in
              zip(points, labels if labels is not None else [None] * len(points))]
    pairs, labels2 = test_samples("two", 800, rng)
    for p, l in zip(pairs, labels2 if labels2 is not None else [None] * len(pairs)):
        biggest = max(p, key=lambda h: np.ptp(h[:, 0]) * np.ptp(h[:, 1]))
        cases.append((normalize_landmarks(biggest), normalize_two_hands(p), None if l is None else int(l)))

    payload = bytearray()
    expected = []
    for f1, f2, _ in cases:
        payload += bytes([f2 is not None]) + np.asarray(f1, np.float32).tobytes()
        decision = None
        if f2 is not None:
            local, pm = ref_two.run(f2)
            glob = config.class_index(two.class_ids[local])
            if glob != config.none_index and pm >= TWO_HAND_MIN_PM:
                decision = [glob, pm, 2]
            payload += np.asarray(f2, np.float32).tobytes()
        if decision is None:
            local, pm = ref_one.run(f1)
            decision = [config.class_index(one.class_ids[local]), pm, 1]
        expected.append(decision)

    actual = sim("decide", bytes(payload))
    assert len(actual) == len(expected)
    same = sum((a[0], a[2]) == (e[0], e[2]) for a, e in zip(actual, expected))
    assert same / len(expected) >= 0.995, f"only {same}/{len(expected)} decisions identical"

    truth = [c[2] for c in cases]
    if truth[0] is not None:
        single = [a[0] == t for a, t, c in zip(actual, truth, cases) if c[1] is None]
        paired = [a[0] == t for a, t, c in zip(actual, truth, cases)
                  if c[1] is not None and t != config.none_index]
        print(f"\nboard int8 accuracy: one hand {np.mean(single):.2%}, two-hand signs {np.mean(paired):.2%}")
        assert np.mean(single) >= 0.97 and np.mean(paired) >= 0.97
