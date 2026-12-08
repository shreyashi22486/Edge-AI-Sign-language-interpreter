"""OpenCV window that acts as the translator's display."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from gesture_common.config import GestureConfig
from gesture_common.serial_protocol import ClassificationResult

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
GREY = (170, 170, 170)
DARK = (30, 30, 30)
ACCENT = (180, 200, 60)       # teal-ish (BGR)
HIGHLIGHT = (80, 220, 255)    # amber (BGR)

CANVAS_W, CANVAS_H = 1280, 720
PREVIEW_W = 720


def _aspect_crop(frame_bgr: np.ndarray, aspect: float) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    if w / h > aspect:
        cw = int(round(h * aspect))
        return frame_bgr[:, (w - cw) // 2:(w - cw) // 2 + cw]
    ch = int(round(w / aspect))
    return frame_bgr[(h - ch) // 2:(h - ch) // 2 + ch, :]


def draw_roi_preview(frame_bgr: np.ndarray, frame_width: int, frame_height: int, width: int) -> np.ndarray:
    """Shows exactly what the "camera sensor" sends, with the hand box the MCU crops."""
    view = _aspect_crop(frame_bgr, frame_width / frame_height)
    height = int(round(width * frame_height / frame_width))
    view = cv2.resize(view, (width, height), interpolation=cv2.INTER_AREA)

    side = min(width, height)
    x0, y0 = (width - side) // 2, (height - side) // 2
    shade = view.copy()
    shade[:, :x0] //= 3
    shade[:, x0 + side:] //= 3
    cv2.rectangle(shade, (x0, y0), (x0 + side - 1, y0 + side - 1), ACCENT, 2)
    cv2.putText(shade, "show your hand inside the box", (x0 + 10, y0 + 28), FONT, 0.6, ACCENT, 2)
    return shade


@dataclass
class TranslatorState:
    words: list[str] = field(default_factory=list)
    last_result: ClassificationResult | None = None
    round_trip_ms: float = 0.0
    fps: float = 0.0
    flash_word: str = ""
    flash_until: float = 0.0
    speak: bool = False
    status: str = ""

    def add_word(self, word: str) -> None:
        self.words.append(word)
        self.words = self.words[-12:]
        self.flash_word = word
        self.flash_until = time.monotonic() + 1.2


def _put_wrapped(canvas, text: str, x: int, y: int, max_width: int, scale: float, color, thickness: int,
                 line_gap: int = 12) -> int:
    words, line = text.split(" "), ""
    (_, line_h), _ = cv2.getTextSize("Ag", FONT, scale, thickness)
    for word in words:
        trial = f"{line} {word}".strip()
        if cv2.getTextSize(trial, FONT, scale, thickness)[0][0] > max_width and line:
            cv2.putText(canvas, line, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)
            y += line_h + line_gap
            line = word
        else:
            line = trial
    if line:
        cv2.putText(canvas, line, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)
    return y


def render(frame_bgr: np.ndarray, model_view: np.ndarray, state: TranslatorState, config: GestureConfig,
           backend_name: str) -> np.ndarray:
    canvas = np.full((CANVAS_H, CANVAS_W, 3), 24, dtype=np.uint8)

    # --- camera preview -------------------------------------------------------
    preview = draw_roi_preview(frame_bgr, config.frame_width, config.frame_height, PREVIEW_W)
    canvas[20:20 + preview.shape[0], 20:20 + PREVIEW_W] = preview
    py = 20 + preview.shape[0]

    if time.monotonic() < state.flash_until and state.flash_word:
        (tw, th), _ = cv2.getTextSize(state.flash_word, FONT, 2.2, 5)
        cx, cy = 20 + (PREVIEW_W - tw) // 2, 20 + preview.shape[0] - 40
        cv2.rectangle(canvas, (cx - 20, cy - th - 20), (cx + tw + 20, cy + 20), DARK, -1)
        cv2.putText(canvas, state.flash_word, (cx, cy), FONT, 2.2, HIGHLIGHT, 5, cv2.LINE_AA)

    # --- translated sentence --------------------------------------------------
    cv2.putText(canvas, "TRANSLATION", (20, py + 40), FONT, 0.6, GREY, 1, cv2.LINE_AA)
    sentence = " ".join(state.words) if state.words else "..."
    _put_wrapped(canvas, sentence, 20, py + 90, PREVIEW_W, 1.4, WHITE, 3)

    # --- right panel -----------------------------------------------------------
    x = PREVIEW_W + 50
    cv2.putText(canvas, "MODEL INPUT (96x96)", (x, 45), FONT, 0.55, GREY, 1, cv2.LINE_AA)
    big = cv2.resize(model_view, (192, 192), interpolation=cv2.INTER_NEAREST)
    canvas[60:252, x:x + 192] = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)

    r = state.last_result
    y = 300
    cv2.putText(canvas, "PREDICTION", (x, y), FONT, 0.55, GREY, 1, cv2.LINE_AA)
    if r is not None:
        gesture = config.classes[r.class_index] if 0 <= r.class_index < config.num_classes else None
        name = gesture.id if gesture else str(r.class_index)
        cv2.putText(canvas, f"{name}", (x, y + 40), FONT, 1.0, WHITE, 2, cv2.LINE_AA)
        bar_w = 420
        cv2.rectangle(canvas, (x, y + 55), (x + bar_w, y + 75), (60, 60, 60), -1)
        cv2.rectangle(canvas, (x, y + 55), (x + int(bar_w * r.confidence), y + 75), ACCENT, -1)
        cv2.putText(canvas, f"{r.confidence * 100:.0f}%", (x + bar_w + 10, y + 72), FONT, 0.55, WHITE, 1)
        stable = config.classes[r.stable_class].id if 0 <= r.stable_class < config.num_classes else "-"
        cv2.putText(canvas, f"stable: {stable}", (x, y + 105), FONT, 0.55, GREY, 1, cv2.LINE_AA)

        y = 450
        cv2.putText(canvas, backend_name, (x, y), FONT, 0.55, HIGHLIGHT, 1, cv2.LINE_AA)
        stats = [f"pre-processing : {r.preprocess_us / 1000:6.2f} ms",
                 f"inference      : {r.inference_us / 1000:6.2f} ms",
                 f"round trip     : {state.round_trip_ms:6.1f} ms",
                 f"frame rate     : {state.fps:6.1f} fps"]
        for i, line in enumerate(stats):
            cv2.putText(canvas, line, (x, y + 28 + 24 * i), FONT, 0.55, WHITE, 1, cv2.LINE_AA)

    # --- gesture cheat sheet ---------------------------------------------------
    y = 590
    for gesture in config.classes:
        if gesture.word:
            cv2.putText(canvas, f"{gesture.word:<10}  {gesture.hint}", (x, y), FONT, 0.42, GREY, 1, cv2.LINE_AA)
            y += 18

    footer = "[C] clear  [BACKSPACE] delete word  [R] reset  [S] speech " + ("ON" if state.speak else "off") + \
             "  [Q] quit"
    cv2.putText(canvas, footer, (20, CANVAS_H - 15), FONT, 0.5, GREY, 1, cv2.LINE_AA)
    if state.status:
        cv2.putText(canvas, state.status, (x, CANVAS_H - 15), FONT, 0.5, (90, 90, 255), 1, cv2.LINE_AA)
    return canvas
