"""Records your own training images with the laptop camera (closes the gap
between public datasets and the real demo setup: your camera, room, lighting).

    gt-collect                    # pre-processing done by the (bit-identical) Python port
    gt-collect --source board     # pre-processing done ON THE STM32 (frames go to the board,
                                  # the board sends back its 96x96 crop, which is saved)

Keys:  0-9 select gesture class    SPACE start/stop recording    Q / ESC quit

Tips: record several short sessions per class (different distance, angle,
hand, background, lighting). For "none" record the empty box, your face, your
arm/hand doing nothing in particular.
"""
from __future__ import annotations

import argparse
import datetime as dt
import time
from pathlib import Path

import cv2
import numpy as np

from gesture_common.config import PROCESSED_DATA_DIR, load_config
from gesture_common.image_preprocessing import camera_frame_from_bgr, crop_resize_gray
from gesture_host.camera_source import CameraSource
from gesture_host.translator_display import draw_roi_preview
from gesture_ml.dataset_io import list_class_images, save_gray_png

WINDOW_NAME = "Gesture Translator - dataset collection"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["laptop", "board"], default="laptop",
                        help="where the crop/resize runs (default: laptop, bit-identical to the board)")
    parser.add_argument("--port", help="serial port of the Nucleo (default: auto-detect)")
    parser.add_argument("--baud", type=int)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--fps", type=float, default=4.0, help="images saved per second while recording")
    parser.add_argument("--output", type=Path, default=PROCESSED_DATA_DIR)
    args = parser.parse_args(argv)

    config = load_config()
    board = None
    if args.source == "board":
        from gesture_host.board_link import BoardLink

        board = BoardLink.open(args.port, args.baud or config.baud_rate)
        print(f"Using STM32 pre-processing: {board.info.get('board')} fw {board.info.get('fw')}")

    counts = {cid: len(files) for cid, files in list_class_images(args.output, config).items()}
    class_index = 1 if config.num_classes > 1 else 0
    recording = False
    session = ""
    saved_in_session = 0
    last_save = 0.0
    prefix = "stm32" if board else "webcam"

    camera = CameraSource(args.camera)
    cv2.namedWindow(WINDOW_NAME)
    print(__doc__)
    try:
        while True:
            frame_bgr = camera.read()
            camera_frame = camera_frame_from_bgr(frame_bgr, config.frame_width, config.frame_height)

            now = time.monotonic()
            want_save = recording and now - last_save >= 1.0 / args.fps
            if board is not None and want_save:
                model_view = board.preprocess(camera_frame)
            else:
                model_view = crop_resize_gray(camera_frame, config.input_width, config.input_height)

            if want_save:
                gesture = config.classes[class_index]
                path = args.output / gesture.id / f"{prefix}_{session}_{saved_in_session:04d}.png"
                save_gray_png(path, model_view)
                saved_in_session += 1
                counts[gesture.id] = counts.get(gesture.id, 0) + 1
                last_save = now

            canvas = render(frame_bgr, model_view, config, class_index, counts, recording)
            cv2.imshow(WINDOW_NAME, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if ord("0") <= key <= ord("9") and key - ord("0") < config.num_classes:
                class_index = key - ord("0")
                recording = False
            elif key == ord(" "):
                recording = not recording
                if recording:
                    session = dt.datetime.now().strftime("%Y%m%dT%H%M%S")
                    saved_in_session = 0
                    print(f"recording '{config.classes[class_index].id}' (session {session})")
                else:
                    print(f"  saved {saved_in_session} images")
    finally:
        camera.close()
        cv2.destroyAllWindows()
        if board is not None:
            board.close()

    print("\nTotals:")
    for cid, n in counts.items():
        print(f"  {cid:<10} {n}")


def render(frame_bgr: np.ndarray, model_view: np.ndarray, config, class_index: int,
           counts: dict[str, int], recording: bool) -> np.ndarray:
    preview = draw_roi_preview(frame_bgr, config.frame_width, config.frame_height, width=640)
    panel = np.full((preview.shape[0], 360, 3), 32, dtype=np.uint8)

    big = cv2.resize(model_view, (288, 288), interpolation=cv2.INTER_NEAREST)
    panel[16:304, 36:324] = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
    cv2.putText(panel, "model input 96x96", (36, 325), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    y = 360
    for i, gesture in enumerate(config.classes):
        selected = i == class_index
        color = (80, 220, 255) if selected else (200, 200, 200)
        text = f"[{i}] {gesture.id:<10} {counts.get(gesture.id, 0):>5}"
        cv2.putText(panel, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2 if selected else 1)
        y += 24
    hint = config.classes[class_index].hint
    cv2.putText(panel, hint[:40], (20, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1)

    if recording:
        cv2.circle(preview, (30, 30), 12, (0, 0, 255), -1)
        cv2.putText(preview, "REC", (50, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.putText(preview, "0-9 class  SPACE rec  Q quit", (10, preview.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return np.hstack([preview, panel])


if __name__ == "__main__":
    main()
