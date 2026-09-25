import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.behavior import analyze_trip, gravity_compensate, summarize  # noqa: E402

CLASS_NAMES = ["still", "walk", "run", "bike", "car", "bus", "train", "subway"]
MODE_HEADING_AXIS = [2, 2, 2, 2, 1, 1, 1, 2]  # still,walk,run,bike,car,bus,train,subway
WINDOWS_PER_MODE = 60  # ~5 min pseudo-trip per mode at 60 x 5s


def main(placement: str) -> None:
    d = np.load(f"datasets/processed/shl2026/{placement}.npz")
    x, y = d["x"], d["y"]
    print(f"\n=== behavior demo on {placement} (raw acc includes gravity) ===\n")
    for mode, name in enumerate(CLASS_NAMES):
        idx = np.where(y == mode)[0][:WINDOWS_PER_MODE]
        if len(idx) < 5:
            continue
        windows = x[idx]
        # per-window gravity compensation then stitch into one pseudo-trip
        lin = np.concatenate([gravity_compensate(w[:, 0:3], alpha=0.9) for w in windows], axis=0)
        gyro = np.concatenate([w[:, 3:6] for w in windows], axis=0)
        speed = np.full(len(gyro), {"bike": 55.0, "car": 60.0, "bus": 40.0, "train": 80.0}.get(mode, 8.0))
        events = analyze_trip(lin, gyro, speed, fs=100.0, heading_axis=MODE_HEADING_AXIS[mode])
        s = summarize(events)
        if not s:
            print(f"  {mode:>8}: no events")
        else:
            parts = ", ".join(f"{k} x{v['count']} (sev {v['max_severity']:.2f})" for k, v in s.items())
            print(f"  {mode:>8}: {parts}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--placement", default="Hips")
    main(p.parse_args().placement)