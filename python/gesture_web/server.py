"""Sanket web server (FastAPI).

    gt-web                 # http://localhost:8000  (opens the browser; uses the STM32 board if plugged in)
    gt-web --port 8080 --no-browser
    gt-web --board off     # laptop only, even if a board is connected
    gt-web --board /dev/cu.usbmodem1103

Browser  --JPEG frames over WebSocket-->  server: MediaPipe hand landmarks (up to 2 hands)
                                                  -> two-hand model (if 2 hands) / one-hand model
                                                  -> smoothing -> committed phrase
Browser  <--JSON: skeletons, prediction, phrase (English + Hindi), board telemetry--

With the NUCLEO-H753ZI plugged in (firmware 2.x), the keypoint features of each
frame go to the board instead (gesture_web/board_bridge.py): the STM32 runs both
models, decides, smooths and shows the phrase on its LCD, and its answer is what
the website displays. Nothing leaves this laptop and the board.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
import time
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from gesture_common.config import MODELS_DIR, PROJECT_ROOT, GestureConfig, load_config
from gesture_common.gesture_smoother import NO_CLASS, GestureSmoother
from gesture_common.hand_tracker import HandObservation, HandTracker
from gesture_common.landmark_classifier import (BASE_MODEL_PATH, ONE_HAND, TWO_HAND, LandmarkClassifier,
                                                active_model_path)
from gesture_common.serial_protocol import build_landmark_packet
from gesture_ml.import_hagrid_landmarks import LANDMARK_DIR
from gesture_web.board_bridge import BoardBridge
from gesture_web.sign_poses import load_sign_poses

STATIC_DIR = Path(__file__).parent / "static"
USER_DIR = LANDMARK_DIR / "user"
RECORD_TARGET_PER_SIGN = 120
TWO_HAND_MIN_CONFIDENCE = 0.6     # below this, a two-hand view falls back to the one-hand model

# Simulated STM32H753 figures, shown while no board is connected (see docs/architecture.md)
MCU_CLOCK_HZ = 480_000_000
MCU_CYCLES_PER_MAC = 1.1          # CMSIS-NN int8 fully-connected on Cortex-M7, estimate
MCU_OVERHEAD_CYCLES = 15_000      # interpreter + quantisation + smoothing, estimate
UART_BAUD = 921_600


# ----------------------------------------------------------------------------
# Shared state: the active models (hot-swapped after personalised training)
# ----------------------------------------------------------------------------

class ModelHolder:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.config = load_config()
        self.one: LandmarkClassifier | None = None
        self.two: LandmarkClassifier | None = None
        self.reload()

    def _load(self, name: str, indices: list[int]) -> LandmarkClassifier | None:
        """Personalised model if it matches the current vocabulary, else the base model.
        (A personal model trained before signs were added would hide the new signs.)"""
        expected = [self.config.class_ids[i] for i in indices]
        for path in (active_model_path(name), MODELS_DIR / f"{name}.npz"):
            if path.exists():
                clf = LandmarkClassifier(path)
                if clf.class_ids == expected:
                    return clf
                print(f"Ignoring {path.name}: trained for a different set of signs (retrain in the Teach tab).")
        return None

    def reload(self) -> None:
        one = self._load(ONE_HAND, self.config.one_hand_indices)
        two = self._load(TWO_HAND, self.config.two_hand_indices)
        with self._lock:
            self.one, self.two = one, two

    def get(self) -> tuple[LandmarkClassifier | None, LandmarkClassifier | None]:
        with self._lock:
            return self.one, self.two

    def info(self) -> dict:
        one, two = self.get()
        if one is None:
            return {"loaded": False}

        def describe(clf):
            if clf is None:
                return None
            m = clf.metadata
            return {"file": clf.path.name, "personalized": clf.path.stem.endswith("_personal"),
                    "hagrid_test_accuracy": m.get("hagrid_test_accuracy"),
                    "user_test_accuracy": m.get("user_test_accuracy"), "int8_bytes": m.get("int8_bytes"),
                    "macs": m.get("macs"), "layers": clf.layer_sizes, "trained_at": m.get("trained_at")}

        d_one, d_two = describe(one), describe(two)
        return {"loaded": True, "one_hand": d_one, "two_hand": d_two,
                "personalized": bool(d_one["personalized"] or (d_two and d_two["personalized"])),
                "hagrid_test_accuracy": d_one["hagrid_test_accuracy"],
                "user_test_accuracy": d_one["user_test_accuracy"]}


@dataclass
class TrainingJob:
    running: bool = False
    lines: list[str] = field(default_factory=list)
    stage: str = ""
    epoch: int = 0
    epochs: int = 0
    result: dict | None = None
    error: str | None = None


# ----------------------------------------------------------------------------
# Per-connection recognition session
# ----------------------------------------------------------------------------

def hand_area(hand: HandObservation) -> float:
    return float(np.ptp(hand.points_px[:, 0]) * np.ptp(hand.points_px[:, 1]))


class RecognitionSession:
    def __init__(self, config: GestureConfig, models: ModelHolder, bridge: BoardBridge | None = None) -> None:
        self.config = config
        self.models = models
        self.bridge = bridge
        self.tracker = HandTracker(num_hands=2)
        s = config.web_smoothing
        self.smoother = GestureSmoother(s.window_size, s.min_votes, s.min_confidence_permille, config.none_index)
        self.recording: dict | None = None
        self.board = False
        self.sequence = 0

    def start_recording(self, sign: str, count: int) -> None:
        if sign not in self.config.class_ids:
            raise ValueError(f"unknown sign {sign}")
        gesture = self.config.classes[self.config.class_index(sign)]
        self.recording = {"sign": sign, "hands": gesture.hands, "also_one": gesture.also_one_hand,
                          "target": max(10, min(count, 300)), "pairs": [], "singles": []}

    # -- classification ---------------------------------------------------------
    def classify(self, hands: list[HandObservation]):
        """Returns (global class index, probability, top-3 list, trace info) for this frame."""
        one, two = self.models.get()
        none = self.config.none_index
        if one is None or not hands:
            return none, 1.0, [], None

        if two is not None and len(hands) >= 2:
            pair = np.stack([hands[0].points_px, hands[1].points_px])
            trace = two.trace(two.features_for(pair))
            local = int(np.argmax(trace.probabilities))
            if two.class_ids[local] != "none" and trace.probabilities[local] >= TWO_HAND_MIN_CONFIDENCE:
                return self._result(two, trace, local, "two-hand")

        trace = one.trace(one.features_for(hands[0].points_px))
        return self._result(one, trace, int(np.argmax(trace.probabilities)), "one-hand")

    def _result(self, clf: LandmarkClassifier, trace, local: int, kind: str):
        order = np.argsort(trace.probabilities)[::-1]
        top = [{"id": clf.class_ids[i], "p": round(float(trace.probabilities[i]), 4)} for i in order[:3]]
        index = self.config.class_index(clf.class_ids[local])
        return index, float(trace.probabilities[local]), top, (clf, trace, kind, order)

    # -- one frame ----------------------------------------------------------------
    def features(self, hands: list[HandObservation]):
        """(one-hand features of the largest hand | None, two-hand features | None): what the board gets."""
        one, two = self.models.get()
        if one is None or not hands:
            return None, None
        f1 = one.features_for(hands[0].points_px)
        f2 = None
        if two is not None and len(hands) >= 2:
            f2 = two.features_for(np.stack([hands[0].points_px, hands[1].points_px]))
        return f1, f2

    # -- one frame ----------------------------------------------------------------
    def process(self, jpeg: bytes) -> dict:
        t0 = time.perf_counter()
        frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return {"type": "error", "message": "bad frame"}
        hands = sorted(self.tracker.detect_all(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), key=hand_area, reverse=True)
        t1 = time.perf_counter()
        index, prob, top, info = self.classify(hands)            # laptop copy (always: top-3 + telemetry)
        t2 = time.perf_counter()
        permille = int(round(prob * 1000))
        model_kind = info[2] if info is not None else None

        # The real board, when connected, makes the decision.
        f1, f2 = self.features(hands)
        board_result = self.bridge.classify(f1, f2) if self.bridge is not None and self.models.get()[0] else None
        if board_result is not None:
            index, permille = board_result.class_index, board_result.confidence_permille
            prob = permille / 1000
            model_kind = {1: "one-hand", 2: "two-hand"}.get(board_result.preprocess_us)

        none = self.config.none_index
        result = self.smoother.update(index, permille)          # mirrors the board's smoother (same rule)
        committed = board_result.committed_class if board_result is not None else result.committed_class
        self.sequence += 1

        message: dict = {"type": "frame", "hands": [{"points": np.round(h.points_norm, 4).tolist()} for h in hands],
                         "prediction": None, "top": top, "committed": None, "hold": 0.0,
                         "source": "board" if board_result is not None else "laptop"}
        if hands and info is not None:
            message["prediction"] = {"index": index, "id": self.config.class_ids[index],
                                     "confidence": round(prob, 4), "model": model_kind}
        if index != none and permille >= self.smoother.min_confidence_permille:
            message["hold"] = min(1.0, self.smoother.votes_for(index) / self.smoother.min_votes)
        if committed >= 0:
            g = self.config.classes[committed]
            message["committed"] = {"id": g.id, "en": g.word, "hi": g.hindi, "translit": g.transliteration}

        self._record(hands, message)
        if self.board:
            message["board"] = self._board_telemetry(info, index, permille, committed, result, hands,
                                                     (t1 - t0) * 1000, (t2 - t1) * 1e6, f1, f2, board_result)
        message["timing_ms"] = {"landmarks": round((t1 - t0) * 1000, 1),
                                "total": round((time.perf_counter() - t0) * 1000, 1)}
        return message

    def _record(self, hands, message) -> None:
        rec = self.recording
        if rec is None:
            return
        if rec["hands"] == 2 and len(hands) >= 2:
            rec["pairs"].append(np.stack([hands[0].points_px, hands[1].points_px]))
        elif hands and (rec["hands"] == 1 or rec["also_one"]):
            # namaste: the camera often sees pressed palms as one hand -> also a one-hand sample
            rec["singles"].append(hands[0].points_px.copy())
        count = len(rec["pairs"]) + len(rec["singles"])
        message["recording"] = {"sign": rec["sign"], "count": count, "target": rec["target"],
                                "hands_needed": 1 if rec["also_one"] else rec["hands"]}
        if count >= rec["target"]:
            files = []
            if rec["pairs"]:
                files.append(save_recording(rec["sign"], np.stack(rec["pairs"]), two_hands=True).name)
            if rec["singles"]:
                files.append(save_recording(rec["sign"], np.stack(rec["singles"])).name)
            message["recording"].update(done=True, file=", ".join(files))
            self.recording = None

    def _board_telemetry(self, info, index, permille, committed, result, hands, landmark_ms, classify_us,
                         f1, f2, board_result) -> dict:
        """What the STM32 sees and does for this frame. With the board connected the
        packet, reply, timing and LCD are the board's own (live); otherwise the
        timing and reply are simulated from the same model."""
        word = self.config.classes[committed].word if committed >= 0 else ""
        live = board_result is not None
        telemetry: dict = {
            "live": live, "hands": len(hands), "landmark_ms": round(landmark_ms, 1),
            "classify_us": round(classify_us, 1),
            "window": [self.config.class_ids[v] if v != NO_CLASS else None for v in self.smoother.window()],
            "window_size": self.smoother.window_size, "min_votes": self.smoother.min_votes,
            "sequence": self.sequence, "committed_word": word,
        }
        packet = build_landmark_packet(f1, f2) if self.models.get()[0] is not None else b""
        telemetry["packet_hex"] = packet.hex()
        if live:
            telemetry["link"] = {"reply": self.bridge.last_reply, "inference_us": board_result.inference_us,
                                 "round_trip_ms": round(self.bridge.round_trip_ms, 2), "lcd": self.bridge.lcd_report,
                                 "uart_ms": round((len(packet) + len(self.bridge.last_reply) + 1) * 10 / UART_BAUD
                                                  * 1000, 2)}
        if info is None:
            telemetry["model"] = None
            if not live:
                telemetry["sim"] = {"reply": f"RES,{self.sequence},{index},{permille},{result.stable_class},"
                                             f"{committed},0,0,{word}", "uart_ms": 0.0, "inference_us": 0.0,
                                    "cycles": 0, "clock_mhz": MCU_CLOCK_HZ // 1_000_000}
            return telemetry

        clf, trace, kind, order = info
        q = clf.quantize_input(trace.features)
        macs = clf.metadata.get("macs", 0)
        if f2 is not None and clf.is_two_hand is False:            # two-hand model ran first, then one-hand
            _, two = self.models.get()
            macs += two.metadata.get("macs", 0) if two is not None else 0
        cycles = int(macs * MCU_CYCLES_PER_MAC + MCU_OVERHEAD_CYCLES)
        inference_us = cycles / MCU_CLOCK_HZ * 1e6
        model_code = 2 if clf.is_two_hand else 1
        reply_line = (f"RES,{self.sequence},{index},{permille},{result.stable_class},{committed},"
                      f"{model_code},{int(inference_us)},{word}")
        telemetry.update({
            "model": kind,
            "layers": clf.layer_sizes,
            "features": np.round(trace.features, 3).tolist(),
            "int8": q.tolist() if q is not None else None,
            "quant": {"scale": clf.metadata.get("input_scale"), "zero_point": clf.metadata.get("input_zero_point")},
            "activations": [np.round(a, 2).tolist() for a in trace.activations],
            "outputs": [{"id": clf.class_ids[i], "p": round(float(trace.probabilities[i]), 4)} for i in order[:6]],
            "int8_bytes": clf.metadata.get("int8_bytes"),
            "macs": macs,
            "sim": {"cycles": cycles, "inference_us": round(inference_us, 1),
                    "uart_ms": round((len(packet) + len(reply_line) + 1) * 10 / UART_BAUD * 1000, 2),
                    "clock_mhz": MCU_CLOCK_HZ // 1_000_000, "reply": reply_line},
        })
        return telemetry

    def close(self) -> None:
        self.tracker.close()


def save_recording(sign: str, samples: np.ndarray, two_hands: bool = False) -> Path:
    USER_DIR.mkdir(parents=True, exist_ok=True)
    path = USER_DIR / f"{sign}_{time.strftime('%Y%m%dT%H%M%S')}_{int(time.time() * 1000) % 1000:03d}.npz"
    key = "hands" if two_hands else "points"
    np.savez_compressed(path, **{key: samples.astype(np.float32)}, label=np.array(sign))
    return path


def recording_counts(config: GestureConfig) -> dict[str, int]:
    counts = {cid: 0 for cid in config.class_ids}
    for path in USER_DIR.glob("*.npz"):
        try:
            data = np.load(path)
            label = str(data["label"])
            key = "hands" if "hands" in data.files else "points"
            if label in counts:
                counts[label] += int(len(data[key]))
        except Exception:  # noqa: BLE001 - ignore a corrupt file
            continue
    return counts


# ----------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------

def create_app(board: str | None = "off", baud_rate: int | None = None) -> FastAPI:
    """board: "auto" (use the STM32 when plugged in), a serial device, or "off"."""
    config = load_config()
    models = ModelHolder()
    job = TrainingJob()
    bridge = BoardBridge(board, baud_rate or config.baud_rate)
    app = FastAPI(title="Sanket")
    app.state.models = models
    app.state.job = job
    app.state.bridge = bridge

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/signs")
    def signs() -> JSONResponse:
        poses = load_sign_poses(config)
        return JSONResponse({
            "signs": [{"id": c.id, "en": c.word, "hi": c.hindi, "translit": c.transliteration, "hint": c.hint,
                       "hands": c.hands, "pose": poses.get(c.id)} for c in config.classes if c.word],
            "none_id": config.class_ids[config.none_index],
            "model": models.info(),
            "record_target": RECORD_TARGET_PER_SIGN,
            "smoothing": {"window": config.web_smoothing.window_size, "votes": config.web_smoothing.min_votes},
        })

    @app.get("/api/board")
    def board_status() -> dict:
        return bridge.status()

    @app.get("/api/model")
    def model_info() -> dict:
        return models.info()

    @app.get("/api/recordings")
    def recordings() -> dict:
        return {"counts": recording_counts(config), "target": RECORD_TARGET_PER_SIGN}

    @app.delete("/api/recordings/{sign}")
    def delete_recordings(sign: str) -> dict:
        if sign not in config.class_ids:
            raise HTTPException(404, "unknown sign")
        for path in USER_DIR.glob(f"{sign}_*.npz"):
            path.unlink()
        return {"counts": recording_counts(config)}

    @app.post("/api/model/reset")
    def reset_model() -> dict:
        for path in MODELS_DIR.glob("*_personal*"):
            path.unlink()
        models.reload()
        return models.info()

    @app.post("/api/train")
    def train() -> dict:
        if job.running:
            raise HTTPException(409, "training already running")
        if not any(recording_counts(config).values()):
            raise HTTPException(400, "record some signs first")
        job.running, job.lines, job.stage, job.epoch, job.epochs = True, [], "", 0, 0
        job.result, job.error = None, None
        threading.Thread(target=run_training, args=(job, models), daemon=True).start()
        return {"started": True}

    @app.get("/api/train/status")
    def train_status() -> dict:
        return {"running": job.running, "stage": job.stage, "epoch": job.epoch, "epochs": job.epochs,
                "result": job.result, "error": job.error, "log": job.lines[-6:], "model": models.info()}

    @app.websocket("/ws/recognize")
    async def recognize(websocket: WebSocket) -> None:
        await websocket.accept()
        session = await run_in_threadpool(RecognitionSession, config, models, bridge)
        try:
            while True:
                message = await websocket.receive()
                if message.get("type") == "websocket.disconnect":
                    break
                if message.get("bytes") is not None:
                    reply = await run_in_threadpool(session.process, message["bytes"])
                    await websocket.send_json(reply)
                elif message.get("text") is not None:
                    command = json.loads(message["text"])
                    kind = command.get("type")
                    if kind == "reset":
                        session.smoother.reset()
                    elif kind == "record":
                        session.start_recording(command["sign"], int(command.get("count", 60)))
                    elif kind == "cancel_record":
                        session.recording = None
                    elif kind == "board":
                        session.board = bool(command.get("on"))
        except WebSocketDisconnect:
            pass
        finally:
            await run_in_threadpool(session.close)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def run_training(job: TrainingJob, models: ModelHolder) -> None:
    """Runs gt-train-landmarks --personalize in a subprocess (keeps TensorFlow out of the server)."""
    command = [sys.executable, "-u", "-m", "gesture_ml.train_landmark_model", "--personalize"]
    try:
        process = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        for line in process.stdout:
            line = line.rstrip()
            if not line or line.startswith(("W0000", "I0000")):
                continue
            job.lines.append(line)
            job.lines = job.lines[-200:]
            match = re.search(r"PROGRESS model=(\S+) epoch=(\d+)/(\d+)", line)
            if match:
                job.stage, job.epoch, job.epochs = match.group(1), int(match.group(2)), int(match.group(3))
            if line.startswith("PROGRESS done"):
                job.result = dict(kv.split("=") for kv in line.split()[2:])
        if process.wait() != 0:
            job.error = "training failed: " + " | ".join(job.lines[-3:])
        else:
            models.reload()
    except Exception as error:  # noqa: BLE001
        job.error = str(error)
    finally:
        job.running = False


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--board", default="auto",
                        help='"auto" (default: use the NUCLEO board when plugged in), a serial port, or "off"')
    args = parser.parse_args(argv)

    if not BASE_MODEL_PATH.exists():
        print("No trained model yet: run gt-train-landmarks first (see README).")
    url = f"http://localhost:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"\n  Sanket is running at {url}\n")
    app = create_app(args.board)
    status = app.state.bridge.status()
    print("  Board: " + (f"connected on {status['port']} ({status['lcd']})" if status["connected"]
                         else f"not connected ({status.get('error') or 'off'}), running on the laptop only") + "\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    app.state.bridge.close()


if __name__ == "__main__":
    main()
