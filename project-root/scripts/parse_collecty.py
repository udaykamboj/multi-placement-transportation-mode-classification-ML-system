"""Build an IMU training pool from Collecty (6 users, 455 trip files, 100 Hz).

Format (verified 2026-09-25): 18-col CSV per file:
  sampleTime,accX,accY,accZ,lChangeTimeacc,gyroX,gyroY,gyroZ,lChangeTimegyro,
  gravX,gravY,gravZ,lChangeTimegrav,magnX,magnY,magnZ,lChangeTimemagn,label
  - `sampleTime` = 'YYYY-MM-DD HH:MM:SS.mmmuuu' (datetime string)
  - acc = linear acceleration (gravity lives in the grav channel), gyr, magn
  - label per row: Car, Bus, Train, Walk, Run, Bike, Tram, E-scooter

Output: raw (N, 500, 9) windows (5 s @ 100 Hz, [acc, gyr, mag]) matching the
SHL-2026 schema (loader applies --stride); y = 0-based SHL-8 index.
Default label map (overridable): Bike->bike, Car->car, Bus->bus, Train->train,
Walk->walk, Run->run, Tram->subway (rail, closest undamped signature), E-scooter->bike.
"""
import argparse
import glob
import os
import time

import numpy as np
import pandas as pd

LABELS = ["still", "walk", "run", "bike", "car", "bus", "train", "subway"]
DEFAULT_MAP = {
    "still": 0, "walk": 1, "run": 2, "bike": 3, "car": 4,
    "bus": 5, "train": 6, "subway": 7, "tram": 7, "e-scooter": 3,
}
WINDOW = 500
STEP = 100
WINDOWS_PER_HOUR = 3600


def _to_ms(dt):
    return int(dt.timestamp() * 1000)


def file_pool(df, label_map, target_modes):
    t = np.array([_to_ms(pd.Timestamp(x)) for x in df["sampleTime"]], np.int64)
    acc = df[["accX", "accY", "accZ"]].to_numpy(np.float32)
    gyr = df[["gyroX", "gyroY", "gyroZ"]].to_numpy(np.float32)
    mag = df[["magnX", "magnY", "magnZ"]].to_numpy(np.float32)
    lab = np.array([label_map.get(str(x).strip().lower(), -1) for x in df["label"]])
    good = np.isin(lab, list(target_modes))
    rows = []
    imu = np.empty((WINDOW, 9), np.float32)
    i = 0
    n = good.shape[0]
    while i < n:
        if good[i] == 0:
            i += 1
            continue
        m = lab[i]
        j = i + 1
        prev_t = t[i]
        while j < n:
            tj = t[j]
            if good[j] == 0 or lab[j] != m or (tj - prev_t) > 2000:
                break
            prev_t = tj
            j += 1
        run = j - i
        if run >= WINDOW:
            for s in range(0, run - WINDOW + 1, STEP):
                imu[:, 0:3] = acc[i + s:i + s + WINDOW]
                imu[:, 3:6] = gyr[i + s:i + s + WINDOW]
                imu[:, 6:9] = mag[i + s:i + s + WINDOW]
                rows.append((imu.copy(), int(m)))
        i = j
    if not rows:
        return None, None
    xs, ys = zip(*rows)
    return np.stack(xs), np.asarray(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="datasets/raw/collecty/Collecty data/archive",
                    help="directory of <user>_<trip>.txt files")
    ap.add_argument("--modes", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7],
                    help="0-based SHL-8 classes to keep (default run,bike,car,bus,train,subway)")
    ap.add_argument("--cap-per-mode", type=int, default=120000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.dir, "*.txt")))
    print(f"{len(files)} files under {args.dir}")
    rng = np.random.default_rng(args.seed)
    per = {m: 0 for m in args.modes}
    cap_total = args.cap_per_mode * len(args.modes) if args.cap_per_mode else 0
    all_x, all_y = [], []
    if cap_total:
        out_dir = os.path.dirname(args.out) or "."
        os.makedirs(out_dir, exist_ok=True)
        tmp_x = os.path.join(out_dir, "_collecty_x_tmp.npy")
        if os.path.exists(tmp_x):
            os.remove(tmp_x)
        x_mm = np.lib.format.open_memmap(tmp_x, mode="w+", dtype=np.float32,
                                         shape=(cap_total, 500, 9), version=(2, 0))
        y_store = np.empty(cap_total, np.int64)
        filled = 0
    for i, f in enumerate(files, 1):
        try:
            df = pd.read_csv(f)
            x, y = file_pool(df, DEFAULT_MAP, set(args.modes))
        except Exception as e:
            print(f"  [{i}/{len(files)}] {os.path.basename(f)}: SKIPPED ({e})")
            continue
        if x is None:
            print(f"  [{i}/{len(files)}] {os.path.basename(f)}: 0")
            continue
        if cap_total:
            use = np.zeros(len(y), bool)
            order = rng.permutation(len(y))
            for k in order:
                mm = int(y[k])
                if per[mm] < args.cap_per_mode:
                    use[k] = True
                    per[mm] += 1
            k = int(use.sum())
            x_mm[filled:filled + k] = x[use]
            y_store[filled:filled + k] = y[use]
            filled += k
        else:
            all_x.append(x)
            all_y.append(y)
            for m in args.modes:
                per[m] += int((y == m).sum())
        if i % 50 == 0:
            print(f"  ...{i}/{len(files)} running {per}")
    if cap_total:
        X = x_mm[:filled]
        Y = y_store[:filled]
        del x_mm
        os.remove(tmp_x) if os.path.exists(tmp_x) else None
    else:
        if not all_x:
            print("no windows produced; nothing written")
            return
        X = np.concatenate(all_x, 0)
        Y = np.concatenate(all_y, 0)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, x=X.astype(np.float32), y=Y.astype(np.int64))
    print(f"wrote {args.out}: x {X.shape} y {Y.shape} {dict(zip(*np.unique(Y, return_counts=True)))}")


if __name__ == "__main__":
    main()