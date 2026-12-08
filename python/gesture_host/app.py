"""Gesture Translator - live demo.

    gt-run                         # STM32 does the work, laptop = camera + display
    gt-run --port /dev/cu.usbmodem1103
    gt-run --backend local         # no board: laptop simulation of the same pipeline
    gt-run --speak                 # also speak each translated word (macOS 'say')
"""
from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import time
from pathlib import Path

import cv2

from gesture_common.config import MODELS_DIR, load_config
from gesture_common.image_preprocessing import (bgr_to_rgb565_bytes, camera_frame_color_from_bgr,
                                                camera_frame_from_bgr, crop_resize_gray)
from gesture_host.camera_source import CameraSource
from gesture_host.translator_display import TranslatorState, render

WINDOW_NAME = "Gesture Translator"


def speak(word: str) -> None:
    if platform.system() == "Darwin" and shutil.which("say"):
        subprocess.Popen(["say", word.lower()])


def open_backend(args, config):
    if args.backend == "local":
        from gesture_host.local_backend import LocalBackend

        backend = LocalBackend(args.model, config)
        return backend, f"LAPTOP SIMULATION ({args.model.name})"

    from gesture_host.board_link import BoardLink

    board = BoardLink.open(args.port, args.baud or config.baud_rate)
    info = board.info
    board_ids = list(board.labels)
    if board_ids != config.class_ids:
        print(f"WARNING: board classes {board_ids} differ from gesture_config.json {config.class_ids}."
              " Re-run gt-export and re-flash the firmware.")
    print(f"Connected to {info.get('board')} on {board.port_name}: fw {info.get('fw')}, "
          f"{info.get('cpu_mhz')} MHz, model '{info.get('model')}', arena {info.get('arena_used')} B")
    return board, f"STM32H753 @ {info.get('cpu_mhz', '?')} MHz  ({info.get('model', '')[:28]})"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=["board", "local"], default="board")
    parser.add_argument("--port", help="serial port (default: auto-detect the ST-LINK)")
    parser.add_argument("--baud", type=int, help="default: value in gesture_config.json")
    parser.add_argument("--pixel-format", choices=["gray8", "rgb565"], default="gray8",
                        help="rgb565: send colour frames, the STM32 also does the grayscale conversion")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", type=Path, default=MODELS_DIR / "gesture_cnn_int8.tflite",
                        help="model for --backend local")
    parser.add_argument("--speak", action="store_true")
    args = parser.parse_args(argv)

    config = load_config()
    backend, backend_name = open_backend(args, config)
    state = TranslatorState(speak=args.speak)
    use_rgb565 = args.pixel_format == "rgb565" and args.backend == "board"

    camera = CameraSource(args.camera)
    cv2.namedWindow(WINDOW_NAME)
    last_frame_time = time.monotonic()
    try:
        while True:
            frame_bgr = camera.read()
            camera_frame = camera_frame_from_bgr(frame_bgr, config.frame_width, config.frame_height)

            t0 = time.monotonic()
            try:
                if use_rgb565:
                    colour = camera_frame_color_from_bgr(frame_bgr, config.frame_width, config.frame_height)
                    result = backend.classify_rgb565(bgr_to_rgb565_bytes(colour), config.frame_width,
                                                     config.frame_height)
                else:
                    result = backend.classify(camera_frame)
                state.status = ""
            except Exception as error:  # keep the UI alive on transient link errors
                state.status = f"link error: {error}"[:60]
                result = None
            t1 = time.monotonic()

            if result is not None:
                state.last_result = result
                state.round_trip_ms = (t1 - t0) * 1000.0
                if result.committed_word:
                    state.add_word(result.committed_word)
                    print(f"> {result.committed_word}")
                    if state.speak:
                        speak(result.committed_word)

            for event in backend.poll_events():
                if event == "BUTTON":           # blue user button on the Nucleo
                    state.words.clear()

            now = time.monotonic()
            state.fps = 0.9 * state.fps + 0.1 * (1.0 / max(now - last_frame_time, 1e-3))
            last_frame_time = now

            model_view = crop_resize_gray(camera_frame, config.input_width, config.input_height)
            cv2.imshow(WINDOW_NAME, render(frame_bgr, model_view, state, config, backend_name))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                state.words.clear()
            elif key in (8, 127) and state.words:
                state.words.pop()
            elif key == ord("r"):
                backend.reset_smoother()
            elif key == ord("s"):
                state.speak = not state.speak
    finally:
        camera.close()
        backend.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
