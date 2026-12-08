"""Imports LeapGestRecog (Kaggle: gti-upm/leapgestrecog) for the classes mapped in
config/gesture_config.json ("leapgestrecog" field, e.g. "01_palm").

    gt-import-leap --dataset-dir ~/datasets/leapGestRecog --max-per-class 800

Layout expected:  <dataset-dir>/<subject 00..09>/<gesture e.g. 01_palm>/*.png
The images are near-infrared (bright hand, dark background), so the hand is
located by Otsu thresholding and cropped as a square. They look different from
a webcam, so use them as extra variety, not as the only data source.
Images are named by subject so a person never appears in both train and test.
"""
from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

import cv2

from gesture_common.config import PROCESSED_DATA_DIR, load_config
from gesture_ml.dataset_io import save_gray_png
from gesture_ml.import_hagrid import square_crop


def hand_square_crop(image, margin: float):
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    points = cv2.findNonZero(mask)
    if points is None:
        return None
    x, y, w, h = cv2.boundingRect(points)
    return square_crop(image, x + w / 2, y + h / 2, max(w, h) * margin)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--max-per-class", type=int, default=800)
    parser.add_argument("--margin", type=float, default=1.2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    config = load_config()
    folder_to_class = {c.leapgestrecog: c.id for c in config.classes if c.leapgestrecog}
    if not folder_to_class:
        raise SystemExit("No class has a 'leapgestrecog' mapping in gesture_config.json")

    files = [p for p in args.dataset_dir.rglob("*.png") if p.parent.name in folder_to_class]
    random.Random(args.seed).shuffle(files)
    print(f"{len(files)} candidate images for {sorted(folder_to_class)}")

    size = (config.input_width, config.input_height)
    counts: dict[str, int] = defaultdict(int)
    for path in files:
        class_id = folder_to_class[path.parent.name]
        if counts[class_id] >= args.max_per_class:
            continue
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        crop = hand_square_crop(image, args.margin) if image is not None else None
        if crop is None:
            continue
        # File name = leap_<subject>_<unique part>: the group (subject) is everything
        # before the last "_", so the unique part must not contain underscores.
        subject = path.parent.parent.name.replace("_", "-")
        unique = f"{path.parent.name}-{path.stem}".replace("_", "-")
        out = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
        save_gray_png(args.output / class_id / f"leap_{subject}_{unique}.png", out)
        counts[class_id] += 1

    print("Imported:")
    for class_id, n in sorted(counts.items()):
        print(f"  {class_id:<10} {n}")


if __name__ == "__main__":
    main()
