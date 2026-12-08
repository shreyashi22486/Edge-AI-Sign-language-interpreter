"""Trains the hand-landmark sign classifiers.

Two small MLPs:
  one-hand model   42 inputs (one hand's shape)            -> background + 20 one-hand signs
  two-hand model   87 inputs (both hands + their geometry) -> background + 4 two-hand signs

    gt-train-landmarks                  # both base models on HaGRID
    gt-train-landmarks --model one      # only the one-hand model
    gt-train-landmarks --personalize    # fine-tune on YOUR recordings (website "Teach" tab)

Outputs (models/), <name> = landmark_classifier | two_hand_classifier, [_personal] when personalised:
    <name>.keras  <name>.npz (NumPy weights for the website)  <name>_int8.tflite (for the STM32)
    <name>_report.json  (accuracy + confusion matrix)

Lines starting with "PROGRESS" are parsed by the website.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from gesture_common.config import MODELS_DIR, GestureConfig, load_config
from gesture_common.landmark_features import (FEATURE_SIZE, TWO_HAND_FEATURE_SIZE, augment_landmarks,
                                              augment_two_hands, normalize_landmarks, normalize_two_hands)
from gesture_ml.import_hagrid_landmarks import DEFAULT_OUTPUT as HAGRID_ONE
from gesture_ml.import_hagrid_landmarks import LANDMARK_DIR
from gesture_ml.import_hagrid_landmarks import TWO_HAND_OUTPUT as HAGRID_TWO

USER_DIR = LANDMARK_DIR / "user"


@dataclass
class ModelKind:
    name: str                       # file stem
    title: str
    npz: Path
    array_key: str                  # "points" or "hands"
    feature_size: int
    normalize: Callable
    augment: Callable
    class_indices: Callable[[GestureConfig], list[int]]
    epochs: int


KINDS = {
    "one": ModelKind("landmark_classifier", "one-hand", HAGRID_ONE, "points", FEATURE_SIZE,
                     normalize_landmarks, augment_landmarks, lambda c: c.one_hand_indices, 30),
    "two": ModelKind("two_hand_classifier", "two-hand", HAGRID_TWO, "hands", TWO_HAND_FEATURE_SIZE,
                     normalize_two_hands, augment_two_hands, lambda c: c.two_hand_indices, 40),
}


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def load_hagrid(kind: ModelKind, config: GestureConfig, local_of: dict[int, int]):
    data = np.load(kind.npz)
    if [str(c) for c in data["class_ids"]] != config.class_ids:
        raise SystemExit(f"{kind.npz.name} was built for a different vocabulary: re-run gt-import-hagrid-landmarks")
    labels = np.array([local_of[int(l)] for l in data["labels"]], dtype=np.int64)
    return data[kind.array_key], labels, data["split"]


def load_user_samples(kind: ModelKind, config: GestureConfig, local_of: dict[int, int]):
    """Website recordings. One-hand files hold `points` [N,21,2], two-hand files `hands` [N,2,21,2].
    The last 25 % of every session is held out for testing (frames are time-ordered)."""
    train_x, train_y, test_x, test_y = [], [], [], []
    for path in sorted(USER_DIR.glob("*.npz")):
        data = np.load(path)
        class_id = str(data["label"])
        if kind.array_key not in data.files or class_id not in config.class_ids:
            continue
        index = config.class_index(class_id)
        if index not in local_of:
            continue
        x = data[kind.array_key].astype(np.float32)
        cut = int(len(x) * 0.75)
        train_x.append(x[:cut]); test_x.append(x[cut:])
        train_y += [local_of[index]] * cut
        test_y += [local_of[index]] * (len(x) - cut)
    if not train_x:
        return None
    return np.concatenate(train_x), np.array(train_y), np.concatenate(test_x), np.array(test_y)


class AugmentedBatches:
    """Endless augmented feature batches (vectorised NumPy)."""

    def __init__(self, kind: ModelKind, x, y, batch_size, seed, weights):
        self.kind, self.x, self.y, self.batch_size = kind, x, y, batch_size
        self.rng = np.random.default_rng(seed)
        self.p = weights / weights.sum()

    def steps_per_epoch(self) -> int:
        return max(1, len(self.y) // self.batch_size)

    def __call__(self):
        while True:
            idx = self.rng.choice(len(self.y), self.batch_size, p=self.p)
            yield self.kind.normalize(self.kind.augment(self.x[idx], self.rng)), self.y[idx]


# ----------------------------------------------------------------------------
# Model + export
# ----------------------------------------------------------------------------

def build_model(input_size: int, num_classes: int):
    import keras
    from keras import layers

    inputs = keras.Input(shape=(input_size,), name="landmarks")
    x = inputs
    for units in (256, 128, 64):
        x = layers.Dense(units, activation="relu")(x)
        x = layers.Dropout(0.15)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="classifier")(x)
    return keras.Model(inputs, outputs, name="landmark_mlp")


def export_int8_tflite(model, calibration: np.ndarray, path: Path) -> dict:
    """Writes the int8 model (for the STM32) and returns its quantisation parameters."""
    import tensorflow as tf

    def representative():
        for row in calibration[:600]:
            yield [row[None, :].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    data = converter.convert()
    path.write_bytes(data)

    interpreter = tf.lite.Interpreter(model_content=data)
    inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    return {"int8_bytes": len(data),
            "input_scale": float(inp["quantization"][0]), "input_zero_point": int(inp["quantization"][1]),
            "output_scale": float(out["quantization"][0]), "output_zero_point": int(out["quantization"][1])}


def export_numpy(model, path: Path, class_ids: list[str], metadata: dict) -> None:
    dense = [l for l in model.layers if l.__class__.__name__ == "Dense"]
    arrays = {}
    for i, layer in enumerate(dense):
        w, b = layer.get_weights()
        arrays[f"w{i}"], arrays[f"b{i}"] = w, b
    metadata["macs"] = int(sum(arrays[f"w{i}"].size for i in range(len(dense))))
    np.savez(path, class_ids=np.array(class_ids), metadata=np.array(json.dumps(metadata)), **arrays)


def report(name, y_true, probs, class_ids, none_local=0) -> dict:
    y_pred = probs.argmax(1)
    n = len(class_ids)
    m = np.zeros((n, n), dtype=np.int64)
    np.add.at(m, (y_true, y_pred), 1)
    acc = float((y_pred == y_true).mean())
    signs = y_true != none_local
    sign_acc = float((y_pred[signs] == y_true[signs]).mean()) if signs.any() else float("nan")
    print(f"\n{name}: accuracy {acc * 100:.2f}%  |  signs only {sign_acc * 100:.2f}%  ({len(y_true)} samples)")
    for i, cid in enumerate(class_ids):
        if m[i].sum():
            confused = [f"{class_ids[j]}:{m[i, j]}" for j in np.argsort(m[i])[::-1] if j != i and m[i, j]][:2]
            print(f"  {cid:<16} recall {m[i, i] / m[i].sum() * 100:6.2f}%  ({m[i].sum():>6})  {' '.join(confused)}")
    return {"accuracy": acc, "sign_accuracy": sign_acc, "count": int(len(y_true)), "class_ids": class_ids,
            "confusion": m.tolist()}


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------

def train_kind(kind: ModelKind, config: GestureConfig, personalize: bool, args) -> dict | None:
    import keras
    import tensorflow as tf

    keras.utils.set_random_seed(args.seed)
    indices = kind.class_indices(config)
    local_of = {g: l for l, g in enumerate(indices)}
    class_ids = [config.class_ids[g] for g in indices]
    suffix = "_personal" if personalize else ""
    x, y, split = load_hagrid(kind, config, local_of)
    tr, va, te = split == 0, split == 1, split == 2

    if personalize:
        user = load_user_samples(kind, config, local_of)
        base = MODELS_DIR / f"{kind.name}.keras"
        if user is None:
            print(f"PROGRESS note: no {kind.title} recordings, keeping the base {kind.title} model", flush=True)
            return None
        model = keras.models.load_model(base)
        ux, uy, ux_test, uy_test = user
        rng = np.random.default_rng(args.seed)
        hag = rng.choice(np.flatnonzero(tr), min(80000, int(tr.sum())), replace=False)
        train_x, train_y = np.concatenate([x[hag], ux]), np.concatenate([y[hag], uy])
        weights = np.concatenate([np.full(len(hag), (1 - args.user_weight) / len(hag)),
                                  np.full(len(uy), args.user_weight / len(uy))])
        epochs, lr, steps = args.epochs or 12, 5e-4, 300
    else:
        model = build_model(kind.feature_size, len(indices))
        train_x, train_y = x[tr], y[tr]
        counts = np.bincount(train_y, minlength=len(indices)).astype(np.float64)
        weights = (1.0 / np.maximum(counts, 1))[train_y]                     # balanced classes
        epochs, lr, steps = args.epochs or kind.epochs, 2e-3, None

    batches = AugmentedBatches(kind, train_x, train_y, args.batch_size, args.seed, weights)
    dataset = tf.data.Dataset.from_generator(
        batches, output_signature=(tf.TensorSpec((None, kind.feature_size), tf.float32),
                                   tf.TensorSpec((None,), tf.int64))).prefetch(4)
    val_x, val_y = kind.normalize(x[va]), y[va]
    if personalize:
        val_x = np.concatenate([val_x[:20000], kind.normalize(ux_test)])
        val_y = np.concatenate([val_y[:20000], uy_test])

    model.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    class Progress(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            print(f"PROGRESS model={kind.title} epoch={epoch + 1}/{epochs} acc={logs.get('accuracy', 0):.4f} "
                  f"val_acc={logs.get('val_accuracy', 0):.4f}", flush=True)

    model.fit(dataset, steps_per_epoch=steps or batches.steps_per_epoch(), epochs=epochs,
              validation_data=(val_x, val_y), verbose=0,
              callbacks=[Progress(),
                         keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
                         keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=8,
                                                       restore_best_weights=True)])

    results = {"trained_at": time.strftime("%Y-%m-%d %H:%M"), "personalized": personalize}
    probs = model.predict(kind.normalize(x[te]), batch_size=4096, verbose=0)
    results["hagrid_test"] = report(f"{kind.title} model, HaGRID test (unseen people)", y[te], probs, class_ids)
    if personalize:
        user_probs = model.predict(kind.normalize(ux_test), batch_size=4096, verbose=0)
        results["user_test"] = report(f"{kind.title} model, your held-out recordings", uy_test, user_probs, class_ids)

    model.save(MODELS_DIR / f"{kind.name}{suffix}.keras")
    quant = export_int8_tflite(model, val_x, MODELS_DIR / f"{kind.name}{suffix}_int8.tflite")
    metadata = {"trained_at": results["trained_at"], "personalized": personalize, "kind": kind.title,
                "hagrid_test_accuracy": results["hagrid_test"]["accuracy"],
                "hagrid_sign_accuracy": results["hagrid_test"]["sign_accuracy"], **quant}
    if "user_test" in results:
        metadata["user_test_accuracy"] = results["user_test"]["accuracy"]
    export_numpy(model, MODELS_DIR / f"{kind.name}{suffix}.npz", class_ids, metadata)
    (MODELS_DIR / f"{kind.name}{suffix}_report.json").write_text(json.dumps(results, indent=1))
    return metadata


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["one", "two", "both"], default="both")
    parser.add_argument("--personalize", action="store_true", help="fine-tune on your own recorded signs")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--user-weight", type=float, default=0.5,
                        help="(personalize) fraction of each batch drawn from your recordings")
    args = parser.parse_args(argv)

    config = load_config()
    MODELS_DIR.mkdir(exist_ok=True)
    kinds = ["one", "two"] if args.model == "both" else [args.model]
    summary = {}
    for k in kinds:
        meta = train_kind(KINDS[k], config, args.personalize, args)
        if meta:
            summary[k] = meta
    if args.personalize and not summary:
        raise SystemExit("No recordings in data/landmarks/user/: record signs in the website's Teach tab first.")
    parts = []
    for k, meta in summary.items():
        parts.append(f"{k}_hagrid_test={meta['hagrid_test_accuracy']:.4f}")
        if "user_test_accuracy" in meta:
            parts.append(f"{k}_user_test={meta['user_test_accuracy']:.4f}")
    print("PROGRESS done " + " ".join(parts), flush=True)


if __name__ == "__main__":
    main()
