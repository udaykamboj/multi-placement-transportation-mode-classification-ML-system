"""Extract per-window GPS features + labels from SHL raw daily data.

Streams Location.txt (~1 Hz lat/lon) + Label.txt (100 Hz mode) per day and
emits 5 s windows with GPS transport-mode labels (0..7). GPS features are
computed with haversine from consecutive fixes: mean/max/median/std speed,
total displacement, heading-change stats, straightness, fix rate.

Works for both SHLDataset_User1Hips_v2.zip (release/User1/<DDMMYY>/Hips_*) and
SHLDataset_preview_v1_partN.zip (SHLDataset_preview_v1/UserN/<DDMMYY>/<Plc>_*).

Output: npz with X_gps (N,F) float32, y (N,) int64, plus per-window metadata.
"""
import argparse
import math
import os
import time
import zipfile

import numpy as np

WIN_MS = 5000          # 5 s window
WINDOW = 500           # 100 Hz samples per window
CLASS = ["still","walk","run","bike","car","bus","train","subway"]

def haversine(a_lat, a_lon, b_lat, b_lon):
    R = 6371000.0
    p1, p2 = math.radians(a_lat), math.radians(b_lat)
    dp, dl = math.radians(b_lat - a_lat), math.radians(b_lon - a_lon)
    h = math.sin(dp/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2.0 * R * math.asin(min(1.0, math.sqrt(h)))

def _read_stream(z, name):
    with z.open(name) as f:
        for raw in f:
            for line in raw.split(b"\n"):
                if line:
                    yield line.decode("latin1")

def load_label_codes(z, lname):
    """timestamps (ms) + 8-class mode (0=unannotated, else 1..8 -> 0..7)."""
    ts = np.empty(0, np.int64); mode = np.empty(0, np.int64)
    bufts = []; bufm = []
    for line in _read_stream(z, lname):
        p = line.split()
        if len(p) >= 2:
            try:
                t = int(float(p[0])); m = int(float(p[1]))
            except ValueError:
                continue
            bufts.append(t); bufm.append(m)
            if len(bufts) >= 100000:
                ts = np.concatenate([ts, np.asarray(bufts, np.int64)])
                mode = np.concatenate([mode, np.asarray(bufm, np.int64)])
                bufts = []; bufm = []
    if bufts:
        ts = np.concatenate([ts, np.asarray(bufts, np.int64)])
        mode = np.concatenate([mode, np.asarray(bufm, np.int64)])
    return ts, mode

def load_location(z, lname):
    """ts(ms), lat, lon from Location.txt (fields: ts X Y dir lat lon alt)."""
    ts = np.empty(0, np.int64); lat = np.empty(0, np.float64); lon = np.empty(0, np.float64)
    bts = []; bla = []; blo = []
    for line in _read_stream(z, lname):
        p = line.split()
        if len(p) >= 6 and p[1] != "NaN" and p[4] != "NaN":
            try:
                bts.append(float(p[0])); bla.append(float(p[4])); blo.append(float(p[5]))
            except ValueError:
                continue
            if len(bts) >= 100000:
                ts = np.concatenate([ts, np.asarray(bts, np.int64)])
                lat = np.concatenate([lat, np.asarray(bla)])
                lon = np.concatenate([lon, np.asarray(blo)])
                bts = []; bla = []; blo = []
    if bts:
        ts = np.concatenate([ts, np.asarray(bts, np.int64)])
        lat = np.concatenate([lat, np.asarray(bla)])
        lon = np.concatenate([lon, np.asarray(blo)])
    return ts, lat, lon

def load_motion_win(z, mname, t0_ms):
    """Return the 500-sample 9-ch (lacc0-2,gyr3-5,mag6-8) window for the segment
    starting at t0_ms by reading Motion.txt between [t0, t0+5500) ms using a
    coarse binning (source samples are 10 ms). Returns (W,9) float32 or None."""
    W = np.zeros((500, 9), np.float32)
    # Motion columns: ts, acc0..2(lin), gyr3..5, mag6..8 -> verify mapping
    lo = t0_ms - 50; hi = t0_ms + WIN_MS + 50
    colmap = {2:0, 3:1, 4:2, 5:3, 6:4, 7:5, 8:6, 9:7, 10:8}
    with z.open(mname) as f:
        r = 0
        for raw in f:
            for line in raw.split(b"\n"):
                if not line or line.strip() == b"":
                    continue
                p = line.split()
                if len(p) < 11 or p[1] == "NaN":
                    continue
                try:
                    t = int(float(p[0]))
                except ValueError:
                    continue
                if t < lo:
                    continue
                if t > hi:
                    return W if r >= 500 else None
                o = int(round((t - t0_ms) / 10.0))
                if 0 <= o < 500:
                    for i, j in colmap.items():
                        try:
                            v = float(p[i])
                        except (ValueError, IndexError):
                            v = np.nan
                        W[o, j] = 0.0 if np.isnan(v) else v
                    r += 1
    return W if r >= 500 else None

def window_gps_features(fl, d):
    """fl: sorted array of (ts_ms, lat, lon); d: window duration ms.""" 
    if fl.shape[0] < 2:
        return None
    # first/last timestamp coverage
    span = fl[-1, 0] - fl[0, 0]
    if span <= 0:
        return None
    dlat = np.diff(fl[:, 1]); dlon = np.diff(fl[:, 2])
    dist = np.empty(dlat.shape[0])
    for i in range(dlat.shape[0]):
        dist[i] = haversine(fl[i, 1], fl[i, 2], fl[i+1, 1], fl[i+1, 2])
    dt = np.maximum(np.diff(fl[:, 0]), 1.0)
    speed = dist / (dt / 1000.0)
    tot_dist = float(dist.sum())
    mean_sp = float(speed.mean()); max_sp = float(speed.max()); std_sp = float(speed.std())
    p50 = float(np.median(speed)); p90 = float(np.percentile(speed, 90))
    straight = tot_dist / max(span / 1000.0, 1e-3)  # m traveled per second
    # heading change from absolute bearings between consecutive fixes
    bears = np.arctan2(dlon, dlat)
    hd = np.abs(np.diff(bears))
    hd = np.minimum(hd, 2*np.pi - hd)
    mean_hd = float(hd.mean()) if hd.size else 0.0
    std_hd = float(hd.std()) if hd.size else 0.0
    max_hd = float(hd.max()) if hd.size else 0.0
    n_fix = int(fl.shape[0])
    cov = span / float(d)                      # temporal coverage fraction of window
    f = np.array([
        mean_sp, max_sp, std_sp, p50, p90, tot_dist, straight,
        mean_hd, std_hd, max_hd, n_fix, cov,
    ], np.float32)
    return f

def build(z, prefix, placement, days=None, extract_imu=False):
    """Stream windows for one placement from a zipfile. Returns (X,GPS,Y,META) or (X,GPS,IMU,Y,META)."""
    # gather days
    if days is None:
        names = z.namelist()
        days = sorted({n.split("/")[2] for n in names
                       if n.startswith(prefix) and len(n.split("/")) > 3
                       and (n.split("/")[2][:2].isdigit() or n.split("/")[2][:1] == "m")})
    print(f"build placement={placement} prefix={prefix} days={len(days)}")
    X = []; IMU = []; Y = []; META = []
    for day in days:
        lab = f"{prefix}/{day}/Label.txt"
        locf = None; mot = None
        for cand in (f"{prefix}/{day}/{placement}_Location.txt",
                     f"{prefix}/{day}/{placement}_GPS.txt"):
            try:
                locf = cand; _ = z.getinfo(cand); break
            except KeyError:
                locf = None; continue
        if extract_imu:
            mot = f"{prefix}/{day}/{placement}_Motion.txt"
            try:
                _ = z.getinfo(mot)
            except KeyError:
                mot = None; extract_imu = False
        try:
            _ = z.getinfo(lab)
        except KeyError:
            print(f"  skip {day}: no Label.txt"); continue
        if locf is None:
            print(f"  skip {day}: no Location/gps"); continue
        ts, mode = load_label_codes(z, lab)
        lts, llat, llon = load_location(z, locf)
        print(f"  {day}: label rows={ts.size} loc fixes={lts.size}")
        if ts.size < WINDOW or lts.size < 3:
            continue
        good = mode > 0
        i = 0; n = ts.size
        lj = 0
        while i < n:
            if not good[i]:
                i += 1; continue
            m = int(mode[i]); j = i
            while j < n and good[j] and int(mode[j]) == m:
                j += 1
            run = j - i
            if run >= WINDOW:
                k = i
                while k + WINDOW <= j:
                    t0 = ts[k]
                    while lj < lts.size and lts[lj] < t0:
                        lj += 1
                    e = lj
                    while e < lts.size and lts[e] <= t0 + WIN_MS:
                        e += 1
                    if e - lj >= 2:
                        fl = np.column_stack([lts[lj:e], llat[lj:e], llon[lj:e]])
                        f = window_gps_features(fl, WIN_MS)
                        if f is not None:
                            X.append(f); Y.append(m - 1); META.append((day, int(t0)))
                            if mot:
                                w = load_motion_win(z, mot, int(t0))
                                IMU.append(w if w is not None else np.full((500, 9), np.nan, np.float32))
                    k += WINDOW
            i = j
    if not X:
        print("  -> no windows")
        return None
    X = np.asarray(X, np.float32); Y = np.asarray(Y, np.int64)
    print(f"  -> {X.shape} windows labels={np.bincount(Y, minlength=8).tolist()}")
    if IMU:
        IMU = np.asarray(IMU, np.float32)
        return X, IMU, Y, META
    return X, Y, META

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--places", nargs="+", default=["Hips"])
    ap.add_argument("--days", nargs="*", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="gps")
    ap.add_argument("--imu", action="store_true", help="also extract 500x9 IMU windows")
    args = ap.parse_args()
    z = zipfile.ZipFile(args.zip)
    names = z.namelist()
    # detect archive layout
    user = None
    for cand, px in [("User3", "SHLDataset_preview_v1/User3"),
                     ("User2", "SHLDataset_preview_v1/User2"),
                     ("User1", "SHLDataset_preview_v1/User1"),
                     ("User1", "release/User1")]:
        if any(n.startswith(px + "/") for n in names):
            user, prefix = cand, px
            break
    if user is None:
        raise RuntimeError("unknown archive layout")
    print(f"detected {user} prefix={prefix}")
    allX = []; allY = []; allImu = []; meta = []
    for p in args.places:
        res = build(z, prefix, p, args.days, extract_imu=args.imu)
        if res is None:
            continue
        if len(res) == 4:
            X, imu, Y, M = res
        else:
            X, Y, M = res
            imu = None
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        if args.imu and imu is not None:
            np.savez_compressed(args.out.replace(".npz", f"_{p}.npz"),
                                X=X, y=Y, x_imu=imu)
        else:
            np.savez_compressed(args.out.replace(".npz", f"_{p}.npz"),
                                X=X, y=Y)
        allX.append(X); allY.append(Y)
        if imu is not None:
            allImu.append(imu)
        meta.append(M)
    if allX:
        X = np.concatenate(allX); Y = np.concatenate(allY)
        if allImu:
            X_imu = np.concatenate(allImu)
            np.savez_compressed(args.out, X=X, y=Y, x_imu=X_imu)
        else:
            np.savez_compressed(args.out, X=X, y=Y)
        print(f"TOTAL {user}: GPS={X.shape} IMU={'n/a' if not allImu else X_imu.shape} labels={np.bincount(Y, minlength=8).tolist()}")
        print(f"saved {args.out}")

if __name__ == "__main__":
    main()

# ---- fast combined extractor: parses Label + Location + Motion streaming ----
def load_motion_day(z, mname):
    """Stream Motion.txt once -> np array (T, 9): ts(ms/10 offset), acc0-2,gyr3-5,mag6-8."""
    cols = np.empty((0, 10), np.float64)
    buf = np.full((500000, 10), np.nan, np.float64)
    n = 0; last_t = None
    with z.open(mname) as f:
        for raw in f:
            for line in raw.split(b"\n"):
                if not line or line.strip() == b"":
                    continue
                p = line.split()
                if len(p) < 11 or p[1] == "NaN":
                    continue
                try:
                    t = int(float(p[0]))
                except ValueError:
                    continue
                if n >= buf.shape[0]:
                    buf = np.concatenate([buf, np.full((500000, 10), np.nan, np.float64)])
                try:
                    vals = [float(p[2]), float(p[3]), float(p[4]), float(p[5]),
                            float(p[6]), float(p[7]), float(p[8]), float(p[9]),
                            float(p[10]), float(p[1])]
                except ValueError:
                    continue
                buf[n] = vals; n += 1
    return buf[:n]

def build_fast(z, prefix, placement, days=None):
    """Return aligned (GPS features (N,12), IMU windows (N,500,9), y (N,))."""
    if days is None:
        names = z.namelist()
        days = sorted({n.split("/")[2] for n in names
                       if n.startswith(prefix) and len(n.split("/")) > 3
                       and (n.split("/")[2][:2].isdigit() or n.split("/")[2][:1] == "m")})
    X = []; IMU = []; Y = []; META = []
    for day in days:
        lab = f"{prefix}/{day}/Label.txt"
        locf = None; mot = None
        for cand in (f"{prefix}/{day}/{placement}_Location.txt",
                     f"{prefix}/{day}/{placement}_GPS.txt"):
            try:
                locf = cand; _ = z.getinfo(cand); break
            except KeyError:
                locf = None; continue
        mot = f"{prefix}/{day}/{placement}_Motion.txt"
        try:
            _ = z.getinfo(mot)
        except KeyError:
            mot = None
        try:
            _ = z.getinfo(lab)
        except KeyError:
            print(f"  skip {day}: no Label.txt"); continue
        if locf is None or mot is None:
            continue
        ts, mode = load_label_codes(z, lab)
        lts, llat, llon = load_location(z, locf)
        M = load_motion_day(z, mot)   # (T,10) [cols(acc,gyr,mag), ts]
        mt = M[:, 9]
        print(f"  {day}: label={ts.size} loc={lts.size} motion={M.shape}", flush=True)
        if ts.size < WINDOW or lts.size < 3 or M.shape[0] < WINDOW:
            continue
        good = mode > 0
        i = 0; n = ts.size; lj = 0
        while i < n:
            if not good[i]:
                i += 1; continue
            m = int(mode[i]); j = i
            while j < n and good[j] and int(mode[j]) == m:
                j += 1
            run = j - i
            if run >= WINDOW:
                k = i
                while k + WINDOW <= j:
                    t0 = ts[k]
                    while lj < lts.size and lts[lj] < t0:
                        lj += 1
                    e = lj
                    while e < lts.size and lts[e] <= t0 + WIN_MS:
                        e += 1
                    if e - lj >= 2:
                        fl = np.column_stack([lts[lj:e], llat[lj:e], llon[lj:e]])
                        f = window_gps_features(fl, WIN_MS)
                        if f is not None:
                            si = int(np.searchsorted(mt, t0))
                            if mt.shape[0] < 500:
                                continue
                            w = M[si:si+500, :9].astype(np.float32)
                            if w.shape[0] == 500 and not (np.isnan(w).all(axis=1).all()):
                                X.append(f); Y.append(m - 1); IMU.append(w); META.append((day, int(t0)))
                    k += WINDOW
            i = j
    if not X:
        return None
    return (np.asarray(X, np.float32), np.asarray(IMU, np.float32),
            np.asarray(Y, np.int64), META)
