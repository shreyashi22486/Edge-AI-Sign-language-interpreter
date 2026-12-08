"""Evaluates the int8 .tflite model with the exact MCU input path and prints
accuracy, per-class precision/recall and the confusion matrix.

    gt-evaluate                          # test split of the last training run
    gt-evaluate --split val
    gt-evaluate --data-dir data/demo_check   # any folder laid out as <class_id>/*.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from gesture_common.config import MODELS_DIR, GestureConfig, load_config


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        matrix[t, p] += 1
    return matrix


def print_report(matrix: np.ndarray, class_ids: list[str]) -> float:
    total = matrix.sum()
    accuracy = float(np.trace(matrix) / total) if total else 0.0
    print(f"\nAccuracy: {accuracy * 100:.2f}%  ({np.trace(matrix)}/{total})\n")
    print(f"{'class':<11}{'precision':>10}{'recall':>9}{'support':>9}")
    for i, name in enumerate(class_ids):
        tp = matrix[i, i]
        precision = tp / matrix[:, i].sum() if matrix[:, i].sum() else 0.0
        recall = tp / matrix[i, :].sum() if matrix[i, :].sum() else 0.0
        print(f"{name:<11}{precision:>10.3f}{recall:>9.3f}{matrix[i, :].sum():>9}")

    short = [c[:6] for c in class_ids]
    print("\nConfusion matrix (rows = true, cols = predicted)")
    print(" " * 11 + "".join(f"{s:>8}" for s in short))
    for i, name in enumerate(class_ids):
        print(f"{name:<11}" + "".join(f"{v:>8}" for v in matrix[i]))
    return accuracy


def evaluate_paths(tflite_path: Path, config: GestureConfig, paths: list[Path]) -> float:
    from gesture_common.tflite_classifier import Int8TfliteClassifier
    from gesture_ml.dataset_io import labels_for, load_gray_images

    if not paths:
        print("No images to evaluate.")
        return 0.0
    clf = Int8TfliteClassifier(tflite_path)
    images = load_gray_images(paths, clf.input_width, clf.input_height)
    y_true = labels_for(paths, config)
    y_pred = np.array([clf.predict(img)[0] for img in images])
    return print_report(confusion_matrix(y_true, y_pred, config.num_classes), config.class_ids)


def evaluate_tflite_on_split(tflite_path: Path, config: GestureConfig, split_file: Path, which: str) -> float:
    from gesture_ml.dataset_io import load_split

    split = load_split(split_file)
    paths = getattr(split, which)
    print(f"Evaluating {tflite_path.name} on the {which} split ({len(paths)} images, int8, MCU input path)")
    return evaluate_paths(tflite_path, config, paths)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=MODELS_DIR / "gesture_cnn_int8.tflite")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--data-dir", type=Path, help="evaluate every image in this folder instead")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR, help="folder with dataset_split.json")
    args = parser.parse_args(argv)

    config = load_config()
    if args.data_dir:
        from gesture_ml.dataset_io import list_class_images

        paths = [p for files in list_class_images(args.data_dir, config).values() for p in files]
        evaluate_paths(args.model, config, paths)
    else:
        evaluate_tflite_on_split(args.model, config, args.models_dir / "dataset_split.json", args.split)


if __name__ == "__main__":
    main()
