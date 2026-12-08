"""Hand pose per sign for the illustrations on the website.

Primary source: static/sign_poses.json, landmarks that MediaPipe extracted from
the clean, frontal reference photos of HaGRID's gesture chart (CC BY-SA 4.0).
Fallback (e.g. after changing the vocabulary): for every class, the real HaGRID
hand closest to the class average (a medoid).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from gesture_common.config import MODELS_DIR, GestureConfig
from gesture_common.landmark_features import normalize_landmarks

POSES_PATH = MODELS_DIR / "sign_poses.json"
CURATED_POSES_PATH = Path(__file__).parent / "static" / "sign_poses.json"


def compute_sign_poses(config: GestureConfig, hagrid_npz: Path, per_class: int = 4000) -> dict[str, list]:
    data = np.load(hagrid_npz)
    points, labels = data["points"], data["labels"]
    rng = np.random.default_rng(0)
    poses = {}
    for index, gesture in enumerate(config.classes):
        if not gesture.word:
            continue
        idx = np.flatnonzero(labels == index)
        idx = rng.choice(idx, min(per_class, len(idx)), replace=False)
        feats = normalize_landmarks(points[idx])
        medoid = idx[np.argmin(np.linalg.norm(feats - np.median(feats, axis=0), axis=1))]
        pose = normalize_landmarks(points[medoid]).reshape(21, 2)
        pose[:, 0] *= -1   # mirror: shown like the user's selfie preview
        poses[gesture.id] = np.round(pose, 4).tolist()
    return poses


def load_sign_poses(config: GestureConfig) -> dict[str, list]:
    wanted = [c.id for c in config.classes if c.word]
    curated = json.loads(CURATED_POSES_PATH.read_text()) if CURATED_POSES_PATH.exists() else {}
    if all(cid in curated for cid in wanted):
        return curated
    if POSES_PATH.exists():
        poses = json.loads(POSES_PATH.read_text())
        if all(c.id in poses for c in config.classes if c.word):
            return poses
    from gesture_ml.import_hagrid_landmarks import DEFAULT_OUTPUT

    if not DEFAULT_OUTPUT.exists():
        return {}
    poses = compute_sign_poses(config, DEFAULT_OUTPUT)
    POSES_PATH.write_text(json.dumps(poses))
    return poses
