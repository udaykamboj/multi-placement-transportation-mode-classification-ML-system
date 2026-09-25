import argparse
import os
import time
import zipfile

import numpy as np

ZIP_DIR = "datasets/raw/shl"
OUT_DIR = "datasets/processed/shl2026"
WINDOW = 500
PLACEMENTS = ["Bag", "Hand", "Hips", "Torso"]
CHANNEL_ORDER = ["Acc_x", "Acc_y", "Acc_z", "Gyr_x", "Gyr_y", "Gyr_z", "Mag_x", "Mag_y", "Mag_z"]


def parse_placement(zip_path: str, placement: str) -> None:
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(f"train/{placement}/Label.txt") as flabel:
            labels_raw = [int(l.decode().split()[0]) for l in flabel]
    n = len(labels_raw)
    labels = np.asarray(labels_raw, dtype=np.int64) - 1
    print(f"[{placement}] {n} frames", flush=True)

    arrays = np.empty((n, WINDOW, len(CHANNEL_ORDER)), dtype=np.float32)
    with zipfile.ZipFile(zip_path) as zf:
        handles = [zf.open(f"train/{placement}/{c}.txt") for c in CHANNEL_ORDER]
        try:
            for row in range(n):
                for c, ch in enumerate(handles):
                    arrays[row, :, c] = np.asarray(ch.readline().decode().rstrip("\n").split(), dtype=np.float32)
                if row % 40000 == 0:
                    print(f"  [{placement}] row {row}", flush=True)
        finally:
            for h in handles:
                h.close()

    out = f"{OUT_DIR}/train_{placement}.npz"
    np.savez(out, x=arrays, y=labels)
    counts = {int(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))}
    print(f"[{placement}] saved {arrays.shape} -> {out}, label counts: {counts}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--placement", required=True, choices=PLACEMENTS)
    a = ap.parse_args()
    t0 = time.time()
    zip_path = f"{ZIP_DIR}/SHL-2026-Train_{a.placement}.zip"
    if not os.path.exists(zip_path):
        raise FileNotFoundError(zip_path)
    print(f"parsing {zip_path}", flush=True)
    parse_placement(zip_path, a.placement)
    print(f"done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()