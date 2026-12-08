"""End-to-end test of the website's live pipeline on real photos of unseen people:

    photo -> MediaPipe hand landmarks (on this laptop) -> two-hand / one-hand models
          -> the same decision logic as the website (gesture_web.server)

    gt-eval-photos

Photos come from gt-fetch-hagrid-samples (HaGRID test split). HaGRID photos
often contain a second, relaxed hand: the hand(s) nearest to HaGRID's annotated
box(es) for the sign are evaluated (on a webcam the signing hand is the large one).
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

from gesture_common.config import DATA_DIR, load_config
from gesture_common.hand_tracker import HandTracker
from gesture_ml.fetch_hagrid_samples import SAMPLES_DIR


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotations", type=Path, default=DATA_DIR / "hagrid" / "annotations.zip")
    args = parser.parse_args(argv)

    from gesture_web.server import ModelHolder, RecognitionSession

    config = load_config()
    session = RecognitionSession(config, ModelHolder())
    archive = zipfile.ZipFile(args.annotations)

    correct = total = no_hand = 0
    for index, gesture in enumerate(config.classes):
        photos = sorted((SAMPLES_DIR / gesture.id).glob("*.jpg"))
        if not photos:
            continue
        annotations = json.loads(archive.read(f"annotations/test/{gesture.hagrid}.json"))
        ok = seen = 0
        mistakes = []
        for photo in photos:
            tracker = HandTracker(num_hands=2)
            hands = tracker.detect_all(cv2.cvtColor(cv2.imread(str(photo)), cv2.COLOR_BGR2RGB))
            tracker.close()
            needed = 1 if gesture.also_one_hand else gesture.hands
            if len(hands) < needed:
                no_hand += 1
                continue
            entry = annotations[photo.stem]
            centres = [(b[0] + b[2] / 2, b[1] + b[3] / 2) for b, l in zip(entry["bboxes"], entry["labels"])
                       if l == gesture.hagrid]
            # order the hands: closest to an annotated sign box first
            hands.sort(key=lambda h: min(float(np.hypot(*(h.points_norm.mean(0) - c))) for c in centres))
            predicted, *_ = session.classify(hands[:2] if gesture.hands == 2 else hands[:1])
            seen += 1
            ok += predicted == index
            if predicted != index:
                mistakes.append(config.class_ids[predicted])
        correct, total = correct + ok, total + seen
        tag = " (2 hands)" if gesture.hands == 2 else ""
        print(f"  {gesture.id + tag:<24} {ok:>3}/{seen:<3} {'  wrong: ' + ', '.join(mistakes) if mistakes else ''}")
    session.close()
    print(f"\nEnd-to-end accuracy: {correct / max(total, 1) * 100:.2f}% ({correct}/{total} photos; "
          f"hands not found in {no_hand})")


if __name__ == "__main__":
    main()
