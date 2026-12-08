"""Trains the gesture CNN on data/processed/ and saves models/gesture_cnn.keras.

    gt-train                       # defaults
    gt-train --epochs 60 --width-multiplier 1.5
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from gesture_common.config import MODELS_DIR, PROCESSED_DATA_DIR, load_config
from gesture_ml.dataset_io import (labels_for, load_gray_images, print_class_counts, save_split,
                                   split_dataset)


def build_augmenter():
    import keras
    from keras import layers

    # Mimics what changes between HaGRID photos / sessions and the live demo:
    # hand position & size inside the box, slight tilt, left/right hand, lighting.
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomTranslation(0.12, 0.12, fill_mode="reflect"),
        layers.RandomZoom((-0.25, 0.2), fill_mode="reflect"),
        layers.RandomRotation(0.06, fill_mode="reflect"),
        layers.RandomBrightness(0.25, value_range=(0.0, 1.0)),
        layers.RandomContrast(0.35),
        layers.GaussianNoise(0.02),
    ], name="augmentation")


def make_dataset(images: np.ndarray, labels: np.ndarray, batch_size: int, training: bool, augmenter=None):
    import tensorflow as tf

    x = images[..., None].astype(np.float32) / 255.0
    ds = tf.data.Dataset.from_tensor_slices((x, labels))
    if training:
        ds = ds.shuffle(len(images), reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    if training and augmenter is not None:
        ds = ds.map(lambda a, b: (tf.clip_by_value(augmenter(a, training=True), 0.0, 1.0), b),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def class_weights(labels: np.ndarray, num_classes: int) -> dict[int, float]:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (num_classes * counts)
    return {i: float(w) for i, w in enumerate(weights)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--width-multiplier", type=float, default=1.0)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    import keras
    import tensorflow as tf

    from gesture_ml.model_architecture import build_gesture_cnn

    config = load_config()
    keras.utils.set_random_seed(args.seed)
    print_class_counts(args.data_dir, config)

    split = split_dataset(args.data_dir, config, args.val_fraction, args.test_fraction, args.seed)
    if not split.train or not split.val:
        raise SystemExit("Not enough data: collect or import images first (see docs/dataset_guide.md).")
    save_split(split, args.data_dir, args.output_dir / "dataset_split.json")
    print(f"Split: train={len(split.train)} val={len(split.val)} test={len(split.test)}")

    w, h = config.input_width, config.input_height
    x_train, y_train = load_gray_images(split.train, w, h), labels_for(split.train, config)
    x_val, y_val = load_gray_images(split.val, w, h), labels_for(split.val, config)

    train_ds = make_dataset(x_train, y_train, args.batch_size, training=True, augmenter=build_augmenter())
    val_ds = make_dataset(x_val, y_val, args.batch_size, training=False)

    model = build_gesture_cnn(h, w, config.num_classes, width_multiplier=args.width_multiplier)
    model.compile(optimizer=keras.optimizers.Adam(args.learning_rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "gesture_cnn.keras"
    callbacks = [
        keras.callbacks.ModelCheckpoint(str(model_path), monitor="val_accuracy", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=10, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5),
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
                        class_weight=class_weights(y_train, config.num_classes), callbacks=callbacks)

    model = keras.models.load_model(model_path)
    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    summary = {
        "val_accuracy": float(val_acc),
        "val_loss": float(val_loss),
        "epochs_run": len(history.history["loss"]),
        "class_ids": config.class_ids,
        "input": [h, w],
        "parameters": int(model.count_params()),
        "tensorflow": tf.__version__,
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
    }
    (args.output_dir / "training_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\nBest float model: {model_path}  (val accuracy {val_acc:.3f})")
    print("Next: gt-export   (int8 quantisation + firmware model files)")


if __name__ == "__main__":
    main()
