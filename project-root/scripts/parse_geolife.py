"""Build the GPS-branch labeled split from GeoLife 1.3 (zip-driven).

labels.txt: TSV `Start Time\tEnd Time\tTransportation Mode` (dates %Y/%m/%d %H:%M:%S).
.plt:       6 header lines then lat,lon,0,alt,date,num,time; filename = yyyymmddhhmmss.
Fix absolute time = filename date + row seconds-of-day (rows are same-day as the file).

Output: single npz with per-fix rows
  feat (N,5)  = [t_abs_ms, speed_ms, dheading_rad, ddist_m, gap_flag(>90s)]
  mode (N,)   = mapped 0-based SHL-8-ish (taxi->car, motorcycle->bike)
  raw (N,)    = original GeoLife mode string code
Only fixes inside a labeled segment are kept; the caller chooses the class set.
"""
import argparse
import datetime
import io
import os
import zipfile

import numpy as np

MODES = {  # raw GeoLife string -> (SHL8 code, code int)
    "walk": (1, 0), "run": (2, 1), "bike": (3, 2), "car": (4, 3), "bus": (5, 4),
    "train": (6, 5), "subway": (7, 6), "taxi": (4, 3), "motorcycle": (3, 2),
}
RAWCODE = {v[1]: k for k, v in MODES.items()}


def parse_plt(path_bytes):
    txt = io.TextIOWrapper(io.BytesIO(path_bytes), encoding="utf-8", errors="replace")
    for _ in range(6):
        next(txt)
    lat, lon, ms = [], [], []
    for line in txt:
        p = line.strip().split(",")
        if len(p) >= 5:
            try:
                lat.append(float(p[0])); lon.append(float(p[1]))
                ms.append((float(p[4]) - 25569.0) * 86400000.0)  # Excel serial -> unix ms
            except ValueError:
                pass
    if not lat:
        return None
    return np.array(lat), np.array(lon), np.array(ms)


def features(lat, lon, ms):
    dt_s = np.diff(ms) / 1000.0                                  # signed seconds
    gap = np.concatenate([[0], (dt_s > 90.0).astype(np.float32)])
    dt_s = np.maximum(dt_s, 0.0)
    cum = np.concatenate([[0], np.cumsum(dt_s)])                 # n, seconds from file start
    lat0, lon0 = np.deg2rad(lat[0]), np.deg2rad(lon[0])
    R = 6371000.0 * np.array([np.cos(lat0), 1.0])
    x = R[0] * (np.deg2rad(lon) - lon0)
    y = R[1] * (np.deg2rad(lat) - lat0)
    d = np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2)
    d = np.concatenate([[0], d])                                 # n, meters
    speed = d / np.maximum(np.concatenate([[0], dt_s]), 1.0)     # m/s, floor 1 s gaps
    head = np.arctan2(np.diff(y), np.diff(x))
    dh = np.diff(head)
    dh = np.arctan2(np.sin(dh), np.cos(dh))
    dh = np.concatenate([np.zeros(2, np.float32), dh])           # n
    return np.stack([ms, speed, dh, d, gap], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="datasets/raw/geolife/GeolifeTrajectories1.3.zip")
    ap.add_argument("--out", required=True)
    ap.add_argument("--users", nargs="*", default=None, help="limit to these 3-digit user ids")
    args = ap.parse_args()

    zf = zipfile.ZipFile(args.zip)
    prefix = {n.split("/")[0] for n in zf.namelist()}
    root = next(iter(prefix))
    labs = [n for n in zf.namelist() if n.endswith("/labels.txt")]
    print(f"{len(labs)} labeled users, root prefix '{root}'")

    allfeat, allmode, allraw = [], [], []
    for lp in sorted(labs):
        user = lp.split("/")[-2]
        if args.users and user not in args.users:
            continue
        allfile = []
        for n in zf.namelist():
            if not n.startswith(f"{root}/Data/{user}/Trajectory/") or not n.endswith(".plt"):
                continue
            r = parse_plt(zf.read(n))
            if r is None:
                continue
            allfile.append(features(*r))
        if not allfile:
            print(f"  user {user}: no trajectory data")
            continue
        f_all = np.concatenate(allfile).astype(np.float32)
        t_ms = f_all[:, 0]
        seg = 0
        hits = 0
        for line in io.TextIOWrapper(zf.open(lp), encoding="utf-8"):
            p = line.strip().split("\t")
            if len(p) < 3 or p[2].strip().lower() not in MODES:
                continue
            sm = MODES[p[2].strip().lower()]
            try:
                s0 = datetime.datetime.strptime(p[0].strip(), "%Y/%m/%d %H:%M:%S").timestamp() * 1000
                s1 = datetime.datetime.strptime(p[1].strip(), "%Y/%m/%d %H:%M:%S").timestamp() * 1000
            except ValueError:
                continue
            if s1 < s0:
                continue
            m = (t_ms >= s0) & (t_ms <= s1)
            if int(m.sum()) == 0:
                continue
            hits += 1
            seg += 1
            allfeat.append(f_all[m])
            allmode.append(np.full(int(m.sum()), sm[1]))
            allraw += [p[2].strip().lower()] * int(m.sum())
        print(f"  user {user}: {seg} segments touching GPS ({hits} with fixes)")

    F = np.concatenate(allfeat).astype(np.float32)
    M = np.concatenate(allmode).astype(np.int64)
    R = np.array(allraw)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, feat=F, mode=M, raw=R)
    hist = {RAWCODE[i]: int((M == i).sum()) for i in sorted(set(M.tolist()))}
    print(f"wrote {args.out}: feat {F.shape}  mode hist {hist}")


if __name__ == "__main__":
    main()