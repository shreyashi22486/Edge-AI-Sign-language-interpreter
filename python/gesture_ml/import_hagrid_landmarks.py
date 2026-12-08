"""Builds the landmark training sets from the HaGRIDv2 annotations
(annotations_with_landmarks/annotations.zip, 719 MB, ~1.3 M hands from ~65 k people).

    gt-import-hagrid-landmarks --zip data/hagrid/annotations.zip

Outputs (data/landmarks/):
  hagrid_landmarks.npz   one hand per sample, for the one-hand signs
      points [N, 21, 2]  labels [N] (index into gesture_config classes)  split [N]  users [N]
  hagrid_two_hands.npz   two hands per sample, for the two-hand signs
      hands  [N, 2, 21, 2]  labels [N] (background or a two-hand sign)  split [N]  users [N]
      Background pairs = photos with two hands that are NOT a two-hand sign
      (e.g. a thumbs-up plus a relaxed hand), so a second hand in view does not
      trigger a two-hand phrase.

split: 0 train / 1 val / 2 test (HaGRID's user-disjoint split).
HaGRID landmarks are normalised to the image size, which the annotations do not
store. Most HaGRID photos are 3:4 portrait, so x is scaled by --aspect 0.75; the
training augmentation jitters the aspect to cover the other image shapes.
"""
from __future__ import annotations

import argparse
import json
import zipfile
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

from gesture_common.config import DATA_DIR, load_config

LANDMARK_DIR = DATA_DIR / "landmarks"
DEFAULT_OUTPUT = LANDMARK_DIR / "hagrid_landmarks.npz"
TWO_HAND_OUTPUT = LANDMARK_DIR / "hagrid_two_hands.npz"
SPLITS = {"train": 0, "val": 1, "test": 2}


def valid_hand(hand) -> bool:
    return bool(hand) and len(hand) == 21 and np.isfinite(np.asarray(hand, dtype=np.float64)).all()


def cap_train(labels, splits, limits: dict[int, int], rng) -> np.ndarray:
    keep = np.ones(len(labels), dtype=bool)
    for cls, limit in limits.items():
        idx = np.flatnonzero((labels == cls) & (splits == 0))
        if len(idx) > limit:
            keep[rng.choice(idx, len(idx) - limit, replace=False)] = False
    return keep


def print_table(title, labels, splits, class_ids, indices):
    counts = Counter(zip(labels.tolist(), splits.tolist()))
    print(f"\n{title}\n{'class':<16}{'train':>8}{'val':>8}{'test':>8}")
    for i in indices:
        print(f"{class_ids[i]:<16}{counts[(i, 0)]:>8}{counts[(i, 1)]:>8}{counts[(i, 2)]:>8}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", type=Path, default=DATA_DIR / "hagrid" / "annotations.zip")
    parser.add_argument("--aspect", type=float, default=0.75, help="assumed image width / height")
    parser.add_argument("--max-per-class", type=int, default=30000, help="training hands per class")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    config = load_config()
    one_hand_map: dict[str, int] = {}
    two_hand_map: dict[str, int] = {}
    for i, c in enumerate(config.classes):
        for hg in c.hagrid_classes:
            (two_hand_map if c.hands == 2 else one_hand_map)[hg] = i
            if c.hands == 2 and c.also_one_hand:
                one_hand_map[hg] = i          # each hand of the pair is also a one-hand sample
    for negative in config.hagrid_negative_classes:
        one_hand_map.setdefault(negative, config.none_index)
    wanted_files = set(one_hand_map) | set(two_hand_map)

    one = {"points": [], "labels": [], "split": [], "users": []}
    two = {"hands": [], "labels": [], "split": [], "users": []}
    with zipfile.ZipFile(args.zip) as archive:
        for name in sorted(archive.namelist()):
            parts = name.split("/")
            if len(parts) != 3 or parts[1] not in SPLITS or not parts[2].endswith(".json"):
                continue
            gesture_file = parts[2][:-5]
            if gesture_file not in wanted_files:
                continue
            split = SPLITS[parts[1]]
            n_one = n_two = 0
            for entry in json.loads(archive.read(name)).values():
                user = zlib.crc32(str(entry.get("user_id", "")).encode()) & 0x7FFFFFFF
                labels = entry.get("labels", [])
                hands = entry.get("hand_landmarks", []) or []

                for label, hand in zip(labels, hands):                 # one-hand samples
                    if label in one_hand_map and valid_hand(hand):
                        one["points"].append(np.asarray(hand, dtype=np.float32))
                        one["labels"].append(one_hand_map[label]); one["split"].append(split)
                        one["users"].append(user); n_one += 1

                if len(hands) == 2 and len(labels) == 2 and all(valid_hand(h) for h in hands):
                    if labels[0] == labels[1] and labels[0] in two_hand_map:
                        target = two_hand_map[labels[0]]                 # a two-hand sign
                    elif not any(l in two_hand_map for l in labels):
                        target = config.none_index                        # two unrelated hands
                    else:
                        continue
                    two["hands"].append(np.asarray(hands, dtype=np.float32))
                    two["labels"].append(target); two["split"].append(split)
                    two["users"].append(user); n_two += 1
            print(f"  {parts[1]:<5} {parts[2]:<22} {n_one:>7} single  {n_two:>6} pairs")

    rng = np.random.default_rng(args.seed)
    LANDMARK_DIR.mkdir(parents=True, exist_ok=True)

    points = np.stack(one["points"]); points[..., 0] *= args.aspect
    labels, split, users = (np.asarray(one[k]) for k in ("labels", "split", "users"))
    limits = {i: args.max_per_class * (2 if i == config.none_index else 1) for i in np.unique(labels)}
    keep = cap_train(labels, split, limits, rng)
    np.savez_compressed(DEFAULT_OUTPUT, points=points[keep], labels=labels[keep].astype(np.int16),
                        split=split[keep].astype(np.int8), users=users[keep].astype(np.int32),
                        class_ids=np.array(config.class_ids))
    print_table(f"One-hand set: {keep.sum()} hands -> {DEFAULT_OUTPUT}", labels[keep], split[keep],
                config.class_ids, config.one_hand_indices)

    hands = np.stack(two["hands"]); hands[..., 0] *= args.aspect
    labels, split, users = (np.asarray(two[k]) for k in ("labels", "split", "users"))
    keep = cap_train(labels, split, {config.none_index: args.max_per_class * 2}, rng)
    # also cap background val/test so evaluation stays quick and balanced-ish
    for s in (1, 2):
        idx = np.flatnonzero((labels == config.none_index) & (split == s) & keep)
        if len(idx) > 15000:
            keep[rng.choice(idx, len(idx) - 15000, replace=False)] = False
    np.savez_compressed(TWO_HAND_OUTPUT, hands=hands[keep], labels=labels[keep].astype(np.int16),
                        split=split[keep].astype(np.int8), users=users[keep].astype(np.int32),
                        class_ids=np.array(config.class_ids))
    print_table(f"Two-hand set: {keep.sum()} pairs -> {TWO_HAND_OUTPUT}", labels[keep], split[keep],
                config.class_ids, config.two_hand_indices)


if __name__ == "__main__":
    main()
