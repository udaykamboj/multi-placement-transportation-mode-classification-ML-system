"""Streaming extraction of ALIGNED per-window GPS features + IMU windows + labels.

For each user/placement/day inside a SHL archive (preview v1 or User1Hips v2):
  - Label.txt           -> 100 Hz 8-class mode
  - Location/GPS.txt    -> 1 Hz lat/lon fixes
  - Motion.txt          -> 100 Hz 9-ch IMU (lacc0-2,gyr3-5,mag6-8) WITH timestamps
Windows: non-overlapping 5 s (500 rows) within same-mode runs, GPS features from
fixes in the window, IMU aligned by motion timestamp. Streams Motion to a temp
memmap per day to bound RAM. Output npz: X_gps (N,12), x_imu (N,500,9), y (N,).
"""
import argparse
import math
import os
import tempfile
import time
import zipfile

import numpy as np

WIN_MS = 5000
WINDOW = 500

def haversine(a_lat, a_lon, b_lat, b_lon):
    R = 6371000.0
    p1, p2 = math.radians(a_lat), math.radians(b_lat)
    dp, dl = math.radians(b_lat - a_lat), math.radians(b_lon - a_lon)
    h = math.sin(dp/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2.0*R*math.asin(min(1.0, math.sqrt(h)))

def _iter_lines(z, name):
    with z.open(name) as f:
        for raw in f:
            for line in raw.split(b"\n"):
                if line:
                    yield line.decode("latin1")

def load_labels(z, name):
    ts = np.empty(0, np.int64); md = np.empty(0, np.int64)
    bt = []; bm = []
    for line in _iter_lines(z, name):
        p = line.split()
        if len(p) >= 2:
            try:
                bt.append(float(p[0])); bm.append(int(float(p[1])))
            except ValueError:
                continue
            if len(bt) >= 200000:
                ts = np.concatenate([ts, np.asarray(bt, np.int64)])
                md = np.concatenate([md, np.asarray(bm, np.int64)])
                bt = []; bm = []
    if bt:
        ts = np.concatenate([ts, np.asarray(bt, np.int64)])
        md = np.concatenate([md, np.asarray(bm, np.int64)])
    return ts, md

def load_loc(z, name):
    ts = np.empty(0, np.int64); la = np.empty(0, np.float64); lo = np.empty(0, np.float64)
    bt=[];ba=[];bo=[]
    for line in _iter_lines(z, name):
        p = line.split()
        if len(p) >= 6 and p[1] != "NaN" and p[4] != "NaN":
            try:
                bt.append(float(p[0])); ba.append(float(p[4])); bo.append(float(p[5]))
            except ValueError:
                continue
            if len(bt) >= 100000:
                ts = np.concatenate([ts, np.asarray(bt, np.int64)])
                la = np.concatenate([la, np.asarray(ba)])
                lo = np.concatenate([lo, np.asarray(bo)])
                bt=[];ba=[];bo=[]
    if bt:
        ts = np.concatenate([ts, np.asarray(bt, np.int64)])
        la = np.concatenate([la, np.asarray(ba)])
        lo = np.concatenate([lo, np.asarray(bo)])
    return ts, la, lo

def motion_day(z, name, tmp):
    """Stream Motion.txt into tmp file, return memmap (T,10) [9ch, ts_ms]."""
    nrow = 0
    for line in _iter_lines(z, name):
        nrow += 1
    if nrow < WINDOW:
        return None
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float64, shape=(nrow, 10))
    r = 0
    for line in _iter_lines(z, name):
        p = line.split()
        if len(p) < 11 or p[1] == "NaN":
            continue
        try:
            t = float(p[0])
            vals = [float(p[2]), float(p[3]), float(p[4]),
                    float(p[5]), float(p[6]), float(p[7]),
                    float(p[8]), float(p[9]), float(p[10]), t]
        except (ValueError, IndexError):
            continue
        mm[r] = vals; r += 1
    mm.flush()
    return mm[:r]

def gps_feats(fl):
    if fl.shape[0] < 2:
        return None
    span = fl[-1, 0] - fl[0, 0]
    if span <= 0:
        return None
    dlat = np.diff(fl[:, 1]); dlon = np.diff(fl[:, 2])
    dist = np.array([haversine(fl[i,1], fl[i,2], fl[i+1,1], fl[i+1,2]) for i in range(dlat.shape[0])])
    dt = np.maximum(np.diff(fl[:, 0]), 1.0)
    speed = dist / (dt / 1000.0)
    tot = float(dist.sum()); mn = float(speed.mean()); mx = float(speed.max())
    sd = float(speed.std()); p50 = float(np.median(speed)); p90 = float(np.percentile(speed, 90))
    straight = tot / max(span / 1000.0, 1e-3)
    bears = np.arctan2(dlon, dlat)
    hd = np.abs(np.diff(bears)); hd = np.minimum(hd, 2*np.pi - hd)
    return np.array([mn, mx, sd, p50, p90, tot, straight,
                     float(hd.mean()) if hd.size else 0.0,
                     float(hd.std()) if hd.size else 0.0,
                     float(hd.max()) if hd.size else 0.0,
                     float(fl.shape[0]), float(span / WIN_MS)], np.float32)

def run(z, prefix, place, days, out):
    G=[];I=[];Y=[]
    for day in days:
        lab = f"{prefix}/{day}/Label.txt"
        locf = None
        for c in (f"{prefix}/{day}/{place}_Location.txt", f"{prefix}/{day}/{place}_GPS.txt"):
            try:
                locf = c; _ = z.getinfo(c); break
            except KeyError:
                locf = None
        mot = f"{prefix}/{day}/{place}_Motion.txt"
        try:
            _ = z.getinfo(mot); _ = z.getinfo(lab)
        except KeyError:
            print(f"  skip {day}"); continue
        ts, md = load_labels(z, lab)
        lts, la, lo = load_loc(z, locf)
        tmp = os.path.join(tempfile.gettempdir(), f"m_{day}_{place}.npy")
        M = motion_day(z, mot, tmp)
        if M is None:
            continue
        mt = M[:, 9]
        print(f"  {day}: lab={ts.size} loc={lts.size} mot={M.shape[0]}", flush=True)
        good = md > 0
        i = 0; n = ts.size; lj = 0
        while i < n:
            if not good[i]:
                i += 1; continue
            m = int(md[i]); j = i
            while j < n and good[j] and int(md[j]) == m:
                j += 1
            if j - i >= WINDOW:
                k = i
                while k + WINDOW <= j:
                    t0 = ts[k]
                    while lj < lts.size and lts[lj] < t0:
                        lj += 1
                    e = lj
                    while e < lts.size and lts[e] <= t0 + WIN_MS:
                        e += 1
                    if e - lj >= 2:
                        fl = np.column_stack([lts[lj:e], la[lj:e], lo[lj:e]])
                        f = gps_feats(fl)
                        if f is not None:
                            si = int(np.searchsorted(mt, t0))
                            if si + WINDOW <= M.shape[0]:
                                w = M[si:si+WINDOW, :9].astype(np.float32)
                                G.append(f); Y.append(m - 1); I.append(w)
                    k += WINDOW
            i = j
        try:
            os.remove(tmp)
        except OSError:
            pass
    if not G:
        return None
    G = np.asarray(G, np.float32); I = np.asarray(I, np.float32); Y = np.asarray(Y, np.int64)
    print(f"  {place}: windows={G.shape[0]} (gps{G.shape} imu{I.shape}) labels={np.bincount(Y, minlength=8).tolist()}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, X=G, x_imu=I, y=Y)
    return (G, I, Y)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--places", nargs="+", default=["Hips"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--days", nargs="*", default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    z = zipfile.ZipFile(args.zip)
    names = z.namelist()
    prefix = None; user = None
    for cand, px in [("User3","SHLDataset_preview_v1/User3"), ("User2","SHLDataset_preview_v1/User2"),
                     ("User1","SHLDataset_preview_v1/User1"), ("User1","release/User1")]:
        if any(n.startswith(px + "/") for n in names):
            user, prefix = cand, px; break
    days = args.days
    if days is None:
        days = sorted({n.split("/")[2] for n in names
                       if n.startswith(prefix) and len(n.split("/")) > 3
                       and (n.split("/")[2][:2].isdigit() or n.split("/")[2][:1] == "m")})
    all_g=[]; all_i=[]; all_y=[]
    for p in args.places:
        o = args.out.replace(".npz", f"_{p}{args.tag}.npz")
        res = run(z, prefix, p, days, o)
        if res:
            all_g.append(res[0]); all_i.append(res[1]); all_y.append(res[2])
    if all_g:
        G = np.concatenate(all_g); I = np.concatenate(all_i); Y = np.concatenate(all_y)
        np.savez_compressed(args.out, X=G, x_imu=I, y=Y)
        print(f"TOTAL {user}: {G.shape} labels={np.bincount(Y, minlength=8).tolist()}")

if __name__ == "__main__":
    main()
