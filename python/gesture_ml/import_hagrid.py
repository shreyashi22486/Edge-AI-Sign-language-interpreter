"""Imports hand crops from HaGRID (HAnd Gesture Recognition Image Dataset) into
data/processed/<class_id>/ for the classes mapped in config/gesture_config.json
("hagrid" field).

Works with the full dataset, the 512p version, HaGRIDv2 and the Kaggle
"hagrid-sample-30k-384p" subset: images are found recursively by file name,
annotations are every *.json under --annotations-dir, each shaped like
    { "<image_id>": { "bboxes": [[x, y, w, h], ...],   # normalised, top-left
                      "labels": ["like", "no_gesture"], "user_id": "..." }, ... }

    gt-import-hagrid --images-dir ~/datasets/hagrid/images \\
                     --annotations-dir ~/datasets/hagrid/annotations --max-per-class 1500

Each hand box is cropped as a square, larger than the box by a random margin
(the live demo box contains the hand plus background), converted to grayscale
and resized to the model input size. Random background crops (no hand) are
added to the "none" class. Images are named by HaGRID user_id so one person
never ends up in both training and test sets.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from gesture_common.config import PROCESSED_DATA_DIR, load_config
from gesture_ml.dataset_io import save_gray_png


def square_crop(image: np.ndarray, cx: float, cy: float, side: float) -> np.ndarray:
    """Square crop centred on (cx, cy); pixels outside the image replicate the border."""
    half = side / 2.0
    x0, y0 = int(round(cx - half)), int(round(cy - half))
    s = max(1, int(round(side)))
    h, w = image.shape[:2]
    pad = max(0, -x0, -y0, x0 + s - w, y0 + s - h)
    if pad:
        image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, y0 = x0 + pad, y0 + pad
    return image[y0:y0 + s, x0:x0 + s]


def boxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return not (a[0] + a[2] <= b[0] or b[0] + b[2] <= a[0] or a[1] + a[3] <= b[1] or b[1] + b[3] <= a[1])


def random_background_crop(image: np.ndarray, hand_boxes_px: list, rng: random.Random):
    h, w = image.shape[:2]
    for _ in range(10):
        side = rng.uniform(0.3, 0.6) * min(h, w)
        x, y = rng.uniform(0, w - side), rng.uniform(0, h - side)
        if not any(boxes_overlap((x, y, side, side), box) for box in hand_boxes_px):
            return square_crop(image, x + side / 2, y + side / 2, side)
    return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--annotations-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--max-per-class", type=int, default=1500)
    parser.add_argument("--margin-min", type=float, default=1.3, help="crop side / max(box w, h), lower bound")
    parser.add_argument("--margin-max", type=float, default=2.0)
    parser.add_argument("--background-probability", type=float, default=0.15,
                        help="chance of also taking a no-hand crop from each used image")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    config = load_config()
    hagrid_to_class = {c.hagrid: c.id for c in config.classes if c.hagrid}
    none_id = config.classes[config.none_index].id
    rng = random.Random(args.seed)
    size = (config.input_width, config.input_height)

    print("Indexing images ...")
    image_paths = {p.stem: p for p in args.images_dir.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    print(f"  {len(image_paths)} images")

    entries = []
    for ann_file in sorted(args.annotations_dir.rglob("*.json")):
        for image_id, ann in json.loads(ann_file.read_text()).items():
            if image_id in image_paths and any(lbl in hagrid_to_class for lbl in ann.get("labels", [])):
                entries.append((image_id, ann))
    rng.shuffle(entries)
    print(f"  {len(entries)} annotated images with a mapped gesture")

    counts: dict[str, int] = defaultdict(int)
    for image_id, ann in entries:
        if all(counts[c] >= args.max_per_class for c in hagrid_to_class.values()):
            break
        wanted = [(box, hagrid_to_class[lbl]) for box, lbl in zip(ann["bboxes"], ann["labels"])
                  if lbl in hagrid_to_class and counts[hagrid_to_class[lbl]] < args.max_per_class]
        if not wanted:
            continue
        image = cv2.imread(str(image_paths[image_id]), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        h, w = image.shape
        # File name = hagrid_<user>_<unique part>: grouped by user (see dataset_io.group_key).
        user = str(ann.get("user_id", image_id))[:16].replace("_", "-")
        safe_id = image_id.replace("_", "-")
        hand_boxes_px = [(b[0] * w, b[1] * h, b[2] * w, b[3] * h) for b in ann["bboxes"]]

        for k, (box, class_id) in enumerate(wanted):
            bx, by, bw, bh = box[0] * w, box[1] * h, box[2] * w, box[3] * h
            side = max(bw, bh) * rng.uniform(args.margin_min, args.margin_max)
            crop = square_crop(image, bx + bw / 2, by + bh / 2, side)
            out = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
            save_gray_png(args.output / class_id / f"hagrid_{user}_{safe_id}-{k}.png", out)
            counts[class_id] += 1

        if counts[none_id] < args.max_per_class and rng.random() < args.background_probability:
            crop = random_background_crop(image, hand_boxes_px, rng)
            if crop is not None:
                out = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
                save_gray_png(args.output / none_id / f"hagridbg_{user}_{safe_id}.png", out)
                counts[none_id] += 1

        if sum(counts.values()) % 500 == 0:
            print("  " + ", ".join(f"{c}={n}" for c, n in sorted(counts.items())))

    print("\nImported:")
    for class_id, n in sorted(counts.items()):
        print(f"  {class_id:<10} {n}")


if __name__ == "__main__":
    main()
