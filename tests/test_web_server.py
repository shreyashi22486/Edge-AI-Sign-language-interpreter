"""The website's server, end to end: real HaGRID photos sent over the WebSocket
exactly like the browser does (JPEG, 640 px wide)."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from gesture_common.config import load_config
from gesture_common.landmark_classifier import BASE_MODEL_PATH
from gesture_ml.fetch_hagrid_samples import SAMPLES_DIR

pytestmark = pytest.mark.skipif(not BASE_MODEL_PATH.exists(), reason="base landmark model not trained")


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import gesture_web.server as server

    monkeypatch.setattr(server, "USER_DIR", tmp_path / "user")       # never touch real recordings
    with TestClient(server.create_app()) as c:
        yield c


def browser_jpeg(path) -> bytes:
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    img = cv2.resize(img, (640, round(640 * h / w)), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()


def sample_photo(class_id: str):
    photos = sorted((SAMPLES_DIR / class_id).glob("*.jpg"))
    if not photos:
        pytest.skip("no HaGRID sample photos (gt-fetch-hagrid-samples)")
    return photos


def test_signs_api(client):
    data = client.get("/api/signs").json()
    config = load_config()
    assert len(data["signs"]) == 24 == config.num_classes - 1
    assert all(s["hi"] and s["en"] and s["pose"] for s in data["signs"])
    for s in data["signs"]:
        if s["hands"] == 2:
            assert len(s["pose"]["hands"]) == 2 and all(len(h) == 21 for h in s["pose"]["hands"])
        else:
            assert len(s["pose"]) == 21
    assert data["model"]["loaded"]
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_websocket_recognises_held_sign_once(client):
    config = load_config()
    for photo in sample_photo("yes"):
        frame = browser_jpeg(photo)
        with client.websocket_connect("/ws/recognize") as ws:
            replies = []
            for _ in range(12):                    # the same frame = a sign held still
                ws.send_bytes(frame)
                replies.append(ws.receive_json())
        if replies[-1]["prediction"] and replies[-1]["prediction"]["id"] == "yes":
            break
    else:
        pytest.fail("no 'yes' photo recognised")

    assert replies[0]["hands"] and len(replies[0]["hands"][0]["points"]) == 21
    committed = [r["committed"] for r in replies if r["committed"]]
    assert len(committed) == 1                      # committed exactly once while held
    phrase = committed[0]
    yes = config.classes[config.class_index("yes")]
    assert (phrase["en"], phrase["hi"]) == (yes.word, yes.hindi)
    assert replies[-1]["hold"] == 1.0


def test_no_hand_frame(client):
    blank = cv2.imencode(".jpg", np.full((480, 640, 3), 128, np.uint8))[1].tobytes()
    with client.websocket_connect("/ws/recognize") as ws:
        ws.send_bytes(blank)
        reply = ws.receive_json()
    assert reply["hands"] == [] and reply["committed"] is None


def test_recording_saves_landmarks(client):
    frame = browser_jpeg(sample_photo("hello")[0])
    with client.websocket_connect("/ws/recognize") as ws:
        ws.send_json({"type": "record", "sign": "hello", "count": 10})
        reply = None
        for _ in range(30):
            ws.send_bytes(frame)
            reply = ws.receive_json()
            if reply.get("recording", {}).get("done"):
                break
    assert reply["recording"]["done"]
    counts = client.get("/api/recordings").json()["counts"]
    assert counts["hello"] == 10
    assert client.delete("/api/recordings/hello").json()["counts"]["hello"] == 0


def test_two_hand_sign_recognised(client):
    config = load_config()
    for photo in sample_photo("love"):
        frame = browser_jpeg(photo)
        with client.websocket_connect("/ws/recognize") as ws:
            replies = []
            for _ in range(10):
                ws.send_bytes(frame)
                replies.append(ws.receive_json())
        last = replies[-1]
        if len(last["hands"]) == 2 and last["prediction"] and last["prediction"]["id"] == "love":
            break
    else:
        pytest.fail("no 'love' photo recognised with both hands")
    assert last["prediction"]["model"] == "two-hand"
    committed = [r["committed"] for r in replies if r["committed"]]
    love = config.classes[config.class_index("love")]
    assert [c["en"] for c in committed] == [love.word]


def test_board_telemetry(client):
    frame = browser_jpeg(sample_photo("yes")[0])
    with client.websocket_connect("/ws/recognize") as ws:
        ws.send_bytes(frame)
        assert "board" not in ws.receive_json()            # off by default
        ws.send_json({"type": "board", "on": True})
        ws.send_bytes(frame)
        reply = ws.receive_json()
    board = reply["board"]
    assert board["live"] is False                          # no board: simulated timing / reply
    n = board["layers"][0]
    assert n in (42, 87) and len(board["features"]) == n and len(board["int8"]) == n
    assert all(-128 <= v <= 127 for v in board["int8"])
    packet = bytes.fromhex(board["packet_hex"])            # float32 features, as sent to firmware 2.x
    import struct
    msg_type, fmt, width, height, length = struct.unpack("<BBHHI", packet[4:14])
    assert packet[:4] == b"GTFR" and fmt == 3 and height == 1 and length == 4 * width
    assert (msg_type, width) in ((5, 42), (6, 42 + 87)) and len(packet) == 4 + 10 + length + 2
    from gesture_common.serial_protocol import crc16_ccitt
    assert int.from_bytes(packet[-2:], "little") == crc16_ccitt(packet[4:-2])
    assert [len(a) for a in board["activations"]] == board["layers"][1:-1]
    assert abs(sum(o["p"] for o in board["outputs"]) - 1.0) < 0.05
    assert board["sim"]["reply"].startswith("RES,") and board["sim"]["inference_us"] > 0


# ----------------------------------------------------------------------------
# With a board: the website sends every frame to the STM32 and shows its answer.
# The fake board runs the firmware's own classifier code (tests/fake_board.py).
# ----------------------------------------------------------------------------

@pytest.fixture
def board_client(tmp_path, monkeypatch, firmware_sim_build):
    import os

    import serial  # noqa: F401  (pyserial is needed by the bridge)
    from fastapi.testclient import TestClient

    import gesture_web.server as server
    from fake_board import FirmwareFakeBoard

    monkeypatch.setattr(server, "USER_DIR", tmp_path / "user")
    master, slave = os.openpty()
    board = FirmwareFakeBoard(master, firmware_sim_build / "landmark_inference_sim")
    board.start()
    app = server.create_app(board=os.ttyname(slave), baud_rate=115200)    # pty: speed is irrelevant
    with TestClient(app) as c:
        yield c, board
    app.state.bridge.close()
    board.stop()
    os.close(master)
    os.close(slave)


def test_board_status_api(board_client):
    client, board = board_client
    status = client.get("/api/board").json()
    assert status["connected"] and status["firmware"] == "2.0.0" and status["lcd"] == "LCD ok"
    assert status["model_tag"] == board.tag and status["models_match"]


def test_board_decides_and_commits_once(board_client):
    client, board = board_client
    config = load_config()
    for photo in sample_photo("yes"):
        frame = browser_jpeg(photo)
        with client.websocket_connect("/ws/recognize") as ws:
            ws.send_json({"type": "board", "on": True})
            replies = []
            for _ in range(12):
                ws.send_bytes(frame)
                replies.append(ws.receive_json())
        if replies[-1]["prediction"] and replies[-1]["prediction"]["id"] == "yes":
            break
    else:
        pytest.fail("the board did not recognise any 'yes' photo")

    assert all(r["source"] == "board" for r in replies)
    committed = [r["committed"]["en"] for r in replies if r["committed"]]
    assert committed == [config.classes[config.class_index("yes")].word]
    assert board.lcd_rows[0] == committed[0]                         # the phrase reached the LCD
    live = replies[-1]["board"]
    assert live["live"] and live["link"]["reply"].startswith("RES,") and live["link"]["inference_us"] == 150
    assert board.frames and all(f == (5, 42) for f in board.frames)  # one hand -> 42 float32 features


def test_board_gets_two_hand_frames_and_no_hand_frames(board_client):
    client, board = board_client
    blank = cv2.imencode(".jpg", np.full((480, 640, 3), 128, np.uint8))[1].tobytes()
    for photo in sample_photo("love"):
        with client.websocket_connect("/ws/recognize") as ws:
            ws.send_bytes(blank)
            assert ws.receive_json()["source"] == "board"
            replies = []
            for _ in range(10):
                ws.send_bytes(browser_jpeg(photo))
                replies.append(ws.receive_json())
        if replies[-1]["prediction"] and replies[-1]["prediction"]["id"] == "love":
            break
    else:
        pytest.fail("the board did not recognise any 'love' photo")
    assert (5, 0) in board.frames                                     # "no hand" frame
    assert (6, 42 + 87) in board.frames                               # both hands
    assert replies[-1]["prediction"]["model"] == "two-hand"
