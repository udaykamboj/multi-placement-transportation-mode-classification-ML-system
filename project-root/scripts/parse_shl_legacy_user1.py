"""Build a training pool from the SHL complete dataset (User1-Hips, v2 zip).

Label format (decoded 2026-09-25, cross-validated against labels_track_main):
  Label.txt          -> t tok1 tok2 f3 f4 f5 f6 f7 ; tok1 = 8-class mode
                         (1 Still, 2 Walk, 3 Run, 4 Bike, 5 Car, 6 Bus,
                          7 Train, 8 Subway; 0 = unannotated)
  Hips_Motion.txt    -> t + 21 other cols; acc cols1-3, gyr cols4-6,
                         mag cols7-9; ~20s NaN prologue at day start; 100 Hz.
  Row alignment: Label.txt and Hips_Motion.txt share identical row counts and
  timestamps per day (verified against labels_track_main segment durations).

Output: raw (N, 500, 9) windows (5 s @ 100 Hz, [acc, gyr, mag]) matching the
SHL-2026 processed npz schema; the loader applies --stride at train time.
y = 0-based class index 0..7 (Still..Subway). Windows are emitted only from
runs of >=500 consecutive rows with a single non-zero target mode.
"""
import argparse
import os
import zipfile

import numpy as np

ACC = (1, 2, 3)
GYR = (4, 5, 6)
MAG = (7, 8, 9)
WINDOW = 500  # 5 s at 100 Hz
STEP = 100  # 1 s hop between window starts
WINDOWS_PER_HOUR = 3600  # one window per second of run time


def _bulk_float(zf, name, ncols, dtype):
    with zf.open(name) as f:
        raw = f.read().decode()
    a = np.fromstring(raw, sep=" ", dtype=dtype)
    return a.reshape(-1, ncols)


def day_pool(zf, day, target_modes):
    base = f"release/User1/{day}"
    lab = _bulk_float(zf, f"{base}/Label.txt", 8, np.int64)
    mot = _bulk_float(zf, f"{base}/Hips_Motion.txt", 23, np.float64).astype(np.float32)
    if lab.shape[0] != mot.shape[0]:
        raise ValueError(f"label rows {lab.shape[0]} != motion rows {mot.shape[0]}")
    # mode column (1..8) -> window label (0..7); 0 means unannotated, drop it.
    mode = lab[:, 1]
    tgt = np.isin(mode, list(target_modes))
    good = (tgt & np.isfinite(mot[:, ACC[0]:MAG[2] + 1]).all(axis=1)).astype(np.int8)
    rows = []
    i = 0
    n = good.shape[0]
    imu = np.empty((WINDOW, 9), np.float32)
    while i < n:
        if good[i] == 0:
            i += 1
            continue
        m = mode[i]
        j = i
        while j < n and good[j] == 1 and mode[j] == m:
            j += 1
        run = j - i
        if run >= WINDOW:
            for s in range(0, run - WINDOW + 1, STEP):
                start = i + s
                imu[:, 0:3] = mot[start:start + WINDOW, ACC[0]:ACC[2] + 1]
                imu[:, 3:6] = mot[start:start + WINDOW, GYR[0]:GYR[2] + 1]
                imu[:, 6:9] = mot[start:start + WINDOW, MAG[0]:MAG[2] + 1]
                rows.append((imu.copy(), int(m) - 1))
        i = j
    if not rows:
        return None, None
    xs, ys = zip(*rows)
    return np.stack(xs), np.asarray(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--days", nargs="*", default=None,
                    help="MMDDYY list; default = all days with a Label.txt")
    ap.add_argument("--modes", type=int, nargs="+", default=[4, 5, 6, 7, 8],
                    help="1-based mode codes to keep (default bike,car,bus,train,subway)")
    ap.add_argument("--min-hours-mode", type=float, default=0.0,
                    help="skip days whose per-mode target windows fall below this many hours")
    ap.add_argument("--cap-per-mode", type=int, default=120000,
                    help="max windows per mode across the whole output (0 = unlimited)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    zf = zipfile.ZipFile(args.zip)
    names = zf.namelist()
    days = args.days or sorted({n.split("/")[2] for n in names
                                if n.startswith("release/User1/")
                                and len(n.split("/")) > 3
                                and n.endswith("Label.txt")})
    print(f"processing {len(days)} days, modes={args.modes}, cap/mode={args.cap_per_mode}")

    rng = np.random.default_rng(args.seed)
    per_mode = {m - 1: 0 for m in args.modes}
    per_mode_total = {m - 1: 0 for m in args.modes}
    n_modes = len(args.modes)
    cap_total = args.cap_per_mode * n_modes if args.cap_per_mode else 0
    if cap_total:
        # Stream windows into a disk memmap (bounded by the per-mode cap) so the
        # full pool (up to ~10.8 GB float32) never materializes in RAM (16 GB host).
        out_dir = os.path.dirname(args.out) or "."
        os.makedirs(out_dir, exist_ok=True)
        tmp_x = os.path.join(out_dir, "_pool_x_tmp.npy")
        if os.path.exists(tmp_x):
            os.remove(tmp_x)
        x_mm = np.lib.format.open_memmap(tmp_x, mode="w+", dtype=np.float32,
                                         shape=(cap_total, WINDOW, 9), version=(2, 0))
        y_store = np.empty(cap_total, np.int64)
        filled = 0
    else:
        all_x, all_y = [], []
    for i, d in enumerate(days, 1):
        try:
            x, y = day_pool(zf, d, set(args.modes))
        except Exception as e:
            print(f"  [{i}/{len(days)}] {d}: SKIPPED ({e})")
            continue
        if x is None:
            print(f"  [{i}/{len(days)}] {d}: 0")
            continue
        if args.min_hours_mode:
            thr = int(args.min_hours_mode * WINDOWS_PER_HOUR)
            keep = [m for m in args.modes if (y == (m - 1)).sum() >= thr]
            if not keep:
                print(f"  [{i}/{len(days)}] {d}: skipped (low target hours)")
                continue
            x, y = x[np.isin(y, [k - 1 for k in keep])], y[np.isin(y, [k - 1 for k in keep])]
        if cap_total:
            # greedy in-order cap: keep windows only while the mode still has headroom
            use = np.zeros(len(y), bool)
            for k in range(len(y)):
                mm = int(y[k])
                if per_mode[mm] < args.cap_per_mode:
                    use[k] = True
                    per_mode[mm] += 1
            k = int(use.sum())
        for m in args.modes:
            per_mode_total[m - 1] += int((y == (m - 1)).sum())
        if cap_total:
            x_mm[filled : filled + k] = x[use]
            y_store[filled : filled + k] = y[use]
            filled += k
        else:
            all_x.append(x)
            all_y.append(y)
        print(f"  [{i}/{len(days)}] {d}: +{len(y)}  (kept {per_mode} / raw {per_mode_total})")
    zf.close()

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
        if args.cap_per_mode:
            sel = np.zeros(len(Y), bool)
            for m in args.modes:
                idx = np.where(Y == (m - 1))[0]
                k = min(len(idx), args.cap_per_mode)
                sel[idx[rng.choice(idx.size, k, replace=False)]] = True
            X, Y = X[sel], Y[sel]
    out_dir = os.path.dirname(args.out) or "."
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(args.out, x=X.astype(np.float32), y=Y.astype(np.int64))
    per_mode = {m - 1: int((Y == (m - 1)).sum()) for m in args.modes}
    print(f"wrote {args.out}: x {X.shape} y {Y.shape}  {dict(per_mode)}")


if __name__ == "__main__":
    main()