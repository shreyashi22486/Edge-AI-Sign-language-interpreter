"""Downloads a small set of real HaGRID *test-split* photos per sign, without
downloading the 40 GB class archives: the zip's central directory and the
chosen files are read with HTTP range requests.

    gt-fetch-hagrid-samples --per-class 20

Saved to data/hagrid/samples/<class_id>/<image_id>.jpg. They are used by
gt-eval-photos to test the complete live pipeline (MediaPipe -> features ->
classifier) on people the model never saw.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from gesture_common.config import DATA_DIR, load_config

HAGRID_V2_URL = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/hagrid_v2_zip/{}.zip"
HAGRID_V1_URL = ("https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid/"
                 "hagrid_dataset_new_554800/hagrid_dataset/{}.zip")
SAMPLES_DIR = DATA_DIR / "hagrid" / "samples"


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable file over HTTP range requests (enough for zipfile)."""

    def __init__(self, url: str) -> None:
        self.url, self.position = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as response:
            self.size = int(response.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.position, 2: self.size}[whence]
        self.position = base + offset
        return self.position

    def readinto(self, buffer) -> int:
        n = min(len(buffer), self.size - self.position, 8_000_000)
        if n <= 0:
            return 0
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.position}-{self.position + n - 1}"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        buffer[:len(data)] = data
        self.position += len(data)
        return len(data)


def open_remote_zip(hagrid_class: str) -> zipfile.ZipFile:
    for template in (HAGRID_V2_URL, HAGRID_V1_URL):
        try:
            return zipfile.ZipFile(io.BufferedReader(HttpRangeFile(template.format(hagrid_class)), 1 << 20))
        except Exception:  # noqa: BLE001 - try the other mirror
            continue
    raise RuntimeError(f"cannot open the HaGRID archive for {hagrid_class}")


def test_ids(annotations_zip: Path, hagrid_class: str) -> set[str]:
    with zipfile.ZipFile(annotations_zip) as archive:
        return set(json.loads(archive.read(f"annotations/test/{hagrid_class}.json")))


def fetch_class(class_id: str, hagrid_class: str, per_class: int, annotations_zip: Path, seed: int) -> int:
    out_dir = SAMPLES_DIR / class_id
    existing = len(list(out_dir.glob("*.jpg"))) if out_dir.exists() else 0
    if existing >= per_class:
        return existing
    wanted = test_ids(annotations_zip, hagrid_class)
    archive = open_remote_zip(hagrid_class)
    names = [n for n in archive.namelist() if n.lower().endswith(".jpg") and Path(n).stem in wanted]
    random.Random(seed).shuffle(names)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in names[: per_class - existing]:
        (out_dir / Path(name).name).write_bytes(archive.read(name))
    return len(list(out_dir.glob("*.jpg")))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-class", type=int, default=20)
    parser.add_argument("--annotations", type=Path, default=DATA_DIR / "hagrid" / "annotations.zip")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    config = load_config()
    jobs = [(c.id, c.hagrid) for c in config.classes if c.hagrid and c.word]
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(fetch_class, cid, hg, args.per_class, args.annotations, args.seed): cid
                   for cid, hg in jobs}
        for future, cid in futures.items():
            print(f"  {cid:<16} {future.result()} photos")
    print(f"Saved to {SAMPLES_DIR}")


if __name__ == "__main__":
    main()
