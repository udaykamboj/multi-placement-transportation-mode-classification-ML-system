"""Streaming, low-RAM preparation of the MSRLSTMNP training tensor.

Builds the exact train set train_shl.py would build (placements fs1 subsampled
with frame_stride/stride, optional extra pool, rigid-rotation augmentation with
time-shift, robust per-channel stats, damped per-window norm, clip, channel
mask) but writes it to an on-disk .npy memmap so full-data runs (User1 ~784k
frames x rotation) fit in 16 GB RAM.

Outputs under <out>/<tag>/: x.npy (float32 (N, W, 9)), y.npy (int64 (N,)),
stats.npz (mode, shift, scale, floor, clip, n_extra, stride, frame_stride).
train_shl.py consumes these with --prebuilt <out>/<tag> and trains from the
memmap (lazy page-in, low RSS).

RNG parity with train_shl.stack_rotations: same RandomState(seed), matrices
drawn first then one randint(offs) per window per copy, in the same order, so
the augmented set is byte-identical to the in-RAM path.

Run: .venv/bin/python scripts/prepare_data.py --train Bag Hand Hips Torso \
     --train-user1 --frame-stride 1 --stride 2 --rotate 2 --aug-shift 8 \
     --norm-mode perwin --norm-floor-ratio 0.35 --n-clip 3.0 \
     --mask-channels lacc gyr --seed 7 --tag p2_fs1_accgyr
"""
import argparse
import os
import time

import numpy as np

SHL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets", "processed", "shl2026")
OUT_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets", "processed", "prebuilt")

CHUNK = 65536  # rows per processing chunk (~0.6 GB float32 per buffer)


def index_rows(n, frame_stride, stride, n_time=500):
    win = np.arange(n)[::frame_stride]
    t = np.minimum(np.arange(0, n_time, stride)[:250], n_time - 1)
    return win[:, None], t[None, :]


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--train", nargs="+", default=["Bag", "Hand", "Hips"])
    ap.add_argument("--train-user1", action="store_true")
    ap.add_argument("--frame-stride", type=int, default=1)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--rotate", type=int, default=1, help="rigid rotation augmentation xN (1=off)")
    ap.add_argument("--aug-shift", type=int, default=0)
    ap.add_argument("--norm-mode", choices=["global", "perwin"], default="global")
    ap.add_argument("--norm-floor-ratio", type=float, default=0.35)
    ap.add_argument("--n-clip", type=float, default=3.0)
    ap.add_argument("--mask-channels", nargs="*", choices=["lacc", "gyr", "mag"], default=None)
    ap.add_argument("--extra-pool", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    prefix = "train_" if args.train_user1 else ""
    groups = {"lacc": slice(0, 3), "gyr": slice(3, 6), "mag": slice(6, 9)}
    keep = list((args.mask_channels or ["lacc", "gyr", "mag"]))
    drop = [sl for g, sl in groups.items() if g not in keep]

    # ---- plan the window layout (indices only) ----
    plans = []
    for p in args.train:
        with np.load(os.path.join(SHL_DIR, f"{prefix}{p}.npz")) as d:
            n = int(d["x"].shape[0])
        wc = int(np.arange(n)[:: args.frame_stride].size)
        plans.append((p, n, wc))
    pool_n = 0
    if args.extra_pool:
        with np.load(args.extra_pool) as d:
            pool_n = int(d["y"].shape[0])
        print(f"  pool {args.extra_pool}: {pool_n} rows, time-subsampled by stride {args.stride}")

    n_rows = sum(wc for _, _, wc in plans)
    if args.extra_pool:
        n_rows += pool_n
    n_copies = args.rotate if args.rotate >= 1 else 1
    N = n_rows * n_copies
    print(f"base rows {n_rows} (placements {[(p, wc) for p, n, wc in plans]} + pool {pool_n}), "
          f"rotate x{n_copies} -> {N} windows", flush=True)

    os.makedirs(os.path.join(OUT_ROOT, args.tag), exist_ok=True)
    base_path = os.path.join(OUT_ROOT, args.tag, "_base.npy")
    if os.path.exists(base_path):
        os.remove(base_path)
    base = np.lib.format.open_memmap(base_path, mode="w+", dtype=np.float32,
                                     shape=(n_rows, 250, 9), version=(2, 0))
    # --- stream placements into the base memmap ---
    col = 0
    label_parts = []
    for p, n, wc in plans:
        with np.load(os.path.join(SHL_DIR, f"{prefix}{p}.npz")) as d:
            x = d["x"]
            win, t = index_rows(n, args.frame_stride, args.stride)
            vals = x[win, t].reshape(-1, 250, 9)  # gather to (wc,250,9)
            np.nan_to_num(vals, copy=False, nan=0.0, posinf=0.0, neginf=0.0)  # drop sparse NaN/Inf
            base[col : col + wc] = vals
            label_parts.append(d["y"][win.flatten()].astype(np.int64))
        print(f"  wrote {p} -> base[{col}:{col+wc}]  ({time.time()-t0:.0f}s)", flush=True)
        col += wc
    if args.extra_pool:
        with np.load(args.extra_pool) as d:
            xp = d["x"][:pool_n, :: args.stride]
            base[col : col + pool_n] = np.asarray(xp, np.float32)
            label_parts.append(d["y"][:pool_n].astype(np.int64))
        print(f"  wrote pool      -> base[{col}:{col+pool_n}]  ({time.time()-t0:.0f}s)", flush=True)
        col += pool_n
    base.flush()
    y_arr = np.concatenate(label_parts)
    y_all = np.tile(y_arr, n_copies)
    print(f"label histogram: {np.bincount(y_all, minlength=8).tolist()}", flush=True)

    # ---- rotation plan: exact RNG parity with train_shl.stack_rotations ----
    rot = []
    if n_copies > 1:
        rng = np.random.RandomState(args.seed)
        for _ in range(n_copies - 1):
            m = rng.normal(size=(3, 3)).astype(np.float32)
            q, _ = np.linalg.qr(m)
            r = q.astype(np.float32)
            if np.linalg.det(r) < 0:
                r = -r
            offs = None
            if args.aug_shift:
                offs = rng.randint(-args.aug_shift, args.aug_shift + 1, size=n_rows)
            rot.append((r, offs))
        print(f"rotation augmentation: {n_copies}x ({n_rows} -> {N} windows), shift={args.aug_shift}", flush=True)

    # pass 0: min/max over base for histogram edges
    gmin = np.full(9, np.inf, np.float32)
    gmax = np.full(9, -np.inf, np.float32)
    for i in range(0, n_rows, CHUNK):
        b = base[i : i + CHUNK].reshape(-1, 9)
        b = np.nan_to_num(b, nan=0.0, posinf=0.0, neginf=0.0)
        np.minimum(gmin, b.min(0), out=gmin)
        np.maximum(gmax, b.max(0), out=gmax)
    lo = (gmin - (gmax - gmin) * 0.1).astype(np.float64)
    hi = (gmax + (gmax - gmin) * 0.1).astype(np.float64)
    hi = np.where(np.isfinite(hi), hi, 1.0)
    lo = np.where(np.isfinite(lo), lo, -1.0)
    print(f"per-channel raw range (lo/hi): {lo} / {hi}", flush=True)

    # pass A: per-channel histograms over base + rotated copies (raw values)
    BINS = 1 << 20
    hist = np.zeros((9, BINS), dtype=np.int64)
    span = np.maximum((hi - lo)[:, None], 1e-12)
    edges = np.linspace(0.0, 1.0, BINS + 1)[None, :] * span + lo[:, None]
    for i in range(0, n_rows, CHUNK):
        cb = base[i : i + CHUNK]
        for rr, _ in rot:
            cb = np.concatenate([cb, chunk_rotate(cb, rr)], axis=0)
        flat = cb.reshape(-1, 9)
        idx = np.clip(((flat - lo) / (hi - lo) * BINS).astype(np.int64), 0, BINS - 1)
        for c in range(9):
            hist[c] += np.bincount(idx[:, c], minlength=BINS)
    cum = np.cumsum(hist, axis=1)
    total = cum[:, -1].astype(np.float64)
    p1 = np.zeros(9, np.float32)
    p99 = np.zeros(9, np.float32)
    for c in range(9):
        t1 = total[c] * 0.01
        t99 = total[c] * 0.99
        j1 = int(np.searchsorted(cum[c], t1))
        j99 = int(np.searchsorted(cum[c], t99))
        p1[c] = lo[c] + (hi[c] - lo[c]) * (j1 / BINS)
        p99[c] = lo[c] + (hi[c] - lo[c]) * (j99 / BINS)
    scale = np.maximum((p99 - p1) / 2.0, 1e-6).astype(np.float32)
    shift = ((p99 + p1) / 2.0).astype(np.float32)
    floor = (scale * args.norm_floor_ratio).astype(np.float32)
    print(f"robust stats: p1={p1}  p99={p99}  scale={scale}  shift={shift}  floor={floor}", flush=True)

    # pass B: normalize + clip + mask, stream to final memmap (orig block + rotated blocks)
    x_path = os.path.join(OUT_ROOT, args.tag, "x.npy")
    y_path = os.path.join(OUT_ROOT, args.tag, "y.npy")
    for pth in (x_path, y_path):
        if os.path.exists(pth):
            os.remove(pth)
    out = np.lib.format.open_memmap(x_path, mode="w+", dtype=np.float32,
                                    shape=(N, 250, 9), version=(2, 0))
    for i in range(0, n_rows, CHUNK):
        k = min(CHUNK, n_rows - i)
        b = base[i : i + k]
        cols = []
        if args.norm_mode == "perwin":
            cols.append(chunk_perwin(b, floor))
        else:
            cols.append((b - shift) / scale)
        for rr, offs in rot:
            xr = chunk_rotate(b, rr)
            if offs is not None:
                xr = chunk_roll(xr, offs[i : i + k])
            if args.norm_mode == "perwin":
                cols.append(chunk_perwin(xr, floor))
            else:
                cols.append((xr - shift) / scale)
        block = np.concatenate(cols, axis=0)
        np.clip(block, -args.n_clip, args.n_clip, out=block)
        for sl in drop:
            block[:, :, sl] = 0.0
        out[i : i + k] = block[:k]
        for kc in range(len(rot)):
            out[i + (kc + 1) * n_rows : i + (kc + 1) * n_rows + k] = block[
                (kc + 1) * k : (kc + 2) * k
            ]
        if (i // CHUNK) % 8 == 0:
            print(f"  write pass B @ {i*100//n_rows}%  ({time.time()-t0:.0f}s)", flush=True)
    out.flush()
    del out, base
    if os.path.exists(base_path):
        os.remove(base_path)

    np.save(y_path, y_all)
    np.savez_compressed(
        os.path.join(OUT_ROOT, args.tag, "stats.npz"),
        mode=np.array(args.norm_mode),
        shift=shift, scale=scale, floor=floor,
        clip=np.float32(args.n_clip), rotate=np.int32(n_copies),
        stride=np.int32(args.stride), frame_stride=np.int32(args.frame_stride),
        extra_pool=np.array(args.extra_pool or ""),
    )
    print(f"wrote {x_path} ({N} x 250 x 9) labels={np.bincount(y_all, minlength=8).tolist()} "
          f"({time.time()-t0:.0f}s total)", flush=True)


def chunk_rotate(b, r):
    v = b.reshape(b.shape[0], b.shape[1], 3, 3)
    return np.matmul(v, r.T).reshape(b.shape)


def chunk_roll(b, offs):
    W = b.shape[1]
    idx = (np.arange(W)[None, :] - offs[:, None]) % W
    return b[np.arange(b.shape[0])[:, None], idx, :]


def chunk_perwin(b, floor):
    xn = np.subtract(b, b.mean(axis=1, keepdims=True))
    sd = np.maximum(b.std(axis=1, keepdims=True), floor[None, None, :])
    return np.divide(xn, sd)


if __name__ == "__main__":
    main()