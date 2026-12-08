"""Reading/writing the processed dataset and leakage-free train/val/test splits.

Layout:   data/processed/<class_id>/<source>_<group>_<n>.png   (uint8 grayscale, model input size)

Images that share a *group* (same recording session, same HaGRID photo, same
LeapGestRecog subject) are always kept in the same split, so near-duplicate
webcam frames cannot leak from training into validation/test.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from gesture_common.config import GestureConfig

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass
class DatasetSplit:
    train: list[Path]
    val: list[Path]
    test: list[Path]

    def to_json(self, root: Path) -> dict:
        rel = lambda paths: [str(p.relative_to(root)) for p in paths]  # noqa: E731
        return {"root": str(root), "train": rel(self.train), "val": rel(self.val), "test": rel(self.test)}

    @staticmethod
    def from_json(data: dict, root: Path | None = None) -> "DatasetSplit":
        base = Path(root or data["root"])
        load = lambda key: [base / p for p in data[key]]  # noqa: E731
        return DatasetSplit(load("train"), load("val"), load("test"))


def group_key(path: Path) -> str:
    """'webcam_20261126-1412_0042' -> 'webcam_20261126-1412'."""
    stem = path.stem
    return stem.rsplit("_", 1)[0] if "_" in stem else stem


def list_class_images(data_dir: Path, config: GestureConfig) -> dict[str, list[Path]]:
    images: dict[str, list[Path]] = {}
    for gesture in config.classes:
        folder = data_dir / gesture.id
        files = sorted(p for p in folder.glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS) if folder.exists() else []
        images[gesture.id] = files
    return images


def label_of(path: Path, config: GestureConfig) -> int:
    return config.class_index(path.parent.name)


def split_dataset(data_dir: Path, config: GestureConfig, val_fraction: float,
                  test_fraction: float, seed: int) -> DatasetSplit:
    rng = random.Random(seed)
    split = DatasetSplit([], [], [])

    for class_id, files in list_class_images(data_dir, config).items():
        if not files:
            continue
        groups: dict[str, list[Path]] = defaultdict(list)
        for f in files:
            groups[group_key(f)].append(f)

        if len(groups) >= 3:
            # Group-aware split: whole groups go to one split.
            names = sorted(groups)
            rng.shuffle(names)
            n_total = len(files)
            buckets = {"test": [], "val": [], "train": []}
            counts = {"test": 0, "val": 0}
            for name in names:
                if counts["test"] < test_fraction * n_total:
                    target = "test"
                elif counts["val"] < val_fraction * n_total:
                    target = "val"
                else:
                    target = "train"
                buckets[target].extend(groups[name])
                if target in counts:
                    counts[target] += len(groups[name])
            split.train += buckets["train"]
            split.val += buckets["val"]
            split.test += buckets["test"]
        else:
            # One or two sessions only: use time order (last frames for val/test).
            n = len(files)
            n_test = int(round(n * test_fraction))
            n_val = int(round(n * val_fraction))
            split.train += files[: n - n_val - n_test]
            split.val += files[n - n_val - n_test: n - n_test]
            split.test += files[n - n_test:]
    return split


def load_gray_images(paths: list[Path], width: int, height: int) -> np.ndarray:
    images = np.empty((len(paths), height, width), dtype=np.uint8)
    for i, path in enumerate(paths):
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise IOError(f"cannot read {path}")
        if img.shape != (height, width):
            img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
        images[i] = img
    return images


def labels_for(paths: list[Path], config: GestureConfig) -> np.ndarray:
    return np.array([label_of(p, config) for p in paths], dtype=np.int64)


def save_gray_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def save_split(split: DatasetSplit, data_dir: Path, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split.to_json(data_dir), indent=1))


def load_split(path: Path) -> DatasetSplit:
    return DatasetSplit.from_json(json.loads(path.read_text()))


def print_class_counts(data_dir: Path, config: GestureConfig) -> None:
    print(f"Dataset: {data_dir}")
    for class_id, files in list_class_images(data_dir, config).items():
        sources = defaultdict(int)
        for f in files:
            sources[f.stem.split("_", 1)[0]] += 1
        detail = ", ".join(f"{k}={v}" for k, v in sorted(sources.items()))
        print(f"  {class_id:<10} {len(files):>6}   {detail}")
