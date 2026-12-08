"""Loads config/gesture_config.json: gesture vocabulary and image geometry."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "gesture_config.json"

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
FIRMWARE_DIR = PROJECT_ROOT / "firmware"


@dataclass(frozen=True)
class GestureClass:
    id: str
    word: str                 # English phrase (ASCII: also used by the firmware / LCD)
    hint: str
    hagrid: Optional[str]
    leapgestrecog: Optional[str]
    hindi: str = ""
    transliteration: str = ""
    emoji: str = ""
    hands: int = 1                          # 1 = one-hand sign, 2 = two-hand sign
    hagrid_classes: tuple[str, ...] = ()    # every HaGRID class mapped to this sign
    also_one_hand: bool = False             # two-hand sign the camera often sees as one hand


@dataclass(frozen=True)
class SmoothingConfig:
    window_size: int
    min_votes: int
    min_confidence_permille: int


@dataclass(frozen=True)
class GestureConfig:
    frame_width: int
    frame_height: int
    input_width: int
    input_height: int
    baud_rate: int
    smoothing: SmoothingConfig
    classes: tuple[GestureClass, ...]
    web_smoothing: SmoothingConfig
    hagrid_negative_classes: tuple[str, ...] = ()

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def class_ids(self) -> list[str]:
        return [c.id for c in self.classes]

    @property
    def words(self) -> list[str]:
        return [c.word for c in self.classes]

    @property
    def none_index(self) -> int:
        """Index of the background / no-gesture class (the one with an empty word)."""
        for index, gesture in enumerate(self.classes):
            if gesture.word == "":
                return index
        raise ValueError("gesture_config.json needs one class with an empty word (background)")

    @property
    def one_hand_indices(self) -> list[int]:
        """Classes recognised from a single hand (includes the background class)."""
        return [i for i, c in enumerate(self.classes) if c.hands == 1 or c.also_one_hand]

    @property
    def two_hand_indices(self) -> list[int]:
        """The background class followed by the two-hand signs."""
        return [self.none_index] + [i for i, c in enumerate(self.classes) if c.hands == 2]

    def class_index(self, class_id: str) -> int:
        return self.class_ids.index(class_id)


def load_config(path: Path | str | None = None) -> GestureConfig:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    raw = json.loads(config_path.read_text())

    def hagrid_list(value) -> tuple[str, ...]:
        if not value:
            return ()
        return tuple(value) if isinstance(value, list) else (value,)

    classes = tuple(
        GestureClass(
            id=c["id"],
            word=c["word"],
            hint=c.get("hint", ""),
            hagrid=hagrid_list(c.get("hagrid"))[0] if c.get("hagrid") else None,
            leapgestrecog=c.get("leapgestrecog"),
            hindi=c.get("hindi", ""),
            transliteration=c.get("transliteration", ""),
            emoji=c.get("emoji", ""),
            hands=int(c.get("hands", 1)),
            hagrid_classes=hagrid_list(c.get("hagrid")),
            also_one_hand=bool(c.get("also_one_hand", False)),
        )
        for c in raw["classes"]
    )
    def smoothing_from(d: dict) -> SmoothingConfig:
        return SmoothingConfig(window_size=d["window_size"], min_votes=d["min_votes"],
                               min_confidence_permille=d["min_confidence_permille"])

    config = GestureConfig(
        frame_width=raw["camera_frame"]["width"],
        frame_height=raw["camera_frame"]["height"],
        input_width=raw["model_input"]["width"],
        input_height=raw["model_input"]["height"],
        baud_rate=raw["serial"]["baud_rate"],
        smoothing=smoothing_from(raw["smoothing"]),
        classes=classes,
        web_smoothing=smoothing_from(raw.get("web_smoothing", raw["smoothing"])),
        hagrid_negative_classes=tuple(raw.get("hagrid_negative_classes", [])),
    )
    _ = config.none_index  # validate
    if len(set(config.class_ids)) != config.num_classes:
        raise ValueError("class ids in gesture_config.json must be unique")
    return config
