import os
import time
import zipfile

import numpy as np

ZIP_PATH = "datasets/raw/shl/SHL-2026-Validation.zip"
OUT_DIR = "datasets/processed/shl2026"
WINDOW = 500
PLACEMENTS = ["Bag", "Hand", "Hips", "Torso"]
CHANNEL_ORDER = ["Acc_x", "Acc_y", "Acc_z", "Gyr_x", "Gyr_y", "Gyr_z", "Mag_x", "Mag_y", "Mag_z"]


def parse_placement(zf, placement: str) -> None:
    prefix = f"validation/{placement}/"
    with zf.open(prefix + "Label.txt") as flabel:
        labels_raw = [int(l.decode().split()[0]) for l in flabel]
    n = len(labels_raw)
    labels = np.asarray(labels_raw, dtype=np.int64) - 1
    print(f"  [{placement}] {n} rows", flush=True)

    arrays = np.empty((n, WINDOW, len(CHANNEL_ORDER)), dtype=np.float32)
    handles = [zf.open(prefix + f"{c}.txt") for c in CHANNEL_ORDER]
    try:
        for row in range(n):
            for c, ch in enumerate(handles):
                values = ch.readline().decode().rstrip("\n").split()
                arrays[row, :, c] = np.asarray(values, dtype=np.float32)
            if row % 5000 == 0:
                print(f"  [{placement}] row {row}", flush=True)
    finally:
        for h in handles:
            h.close()

    np.savez(f"{OUT_DIR}/{placement}.npz", x=arrays, y=labels)
    counts = {int(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))}
    print(f"  [{placement}] saved {arrays.shape}, label counts: {counts}")


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH) as zf:
        for placement in PLACEMENTS:
            parse_placement(zf, placement)
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()