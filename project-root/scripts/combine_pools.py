#!/usr/bin/env python3
"""Combine multiple pool npz files into one, capping each mode across the union.
Streams via disk memmap (16 GB host). out: x (N,500,9) float32 + y int64 0-based."""
import argparse
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", required=True)
    ap.add_argument("--cap-per-mode", type=int, default=120000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    per = np.zeros(8, np.int64)
    cap_total = args.cap_per_mode * 8
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tmp = args.out + ".tmp.npy"
    if os.path.exists(tmp):
        os.remove(tmp)
    x_mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32,
                                     shape=(cap_total, 500, 9), version=(2, 0))
    y_store = np.empty(cap_total, np.int64)
    filled = 0
    for pool in args.pools:
        with np.load(pool) as d:
            px = np.asarray(d["x"], dtype=np.float32)
            py = np.asarray(d["y"], np.int64)
        n = px.shape[0]
        order = np.arange(n)  # keep per-source temporal order
        kept = 0
        for k in order:
            mm = int(py[k])
            if per[mm] < args.cap_per_mode:
                x_mm[filled] = px[k]
                y_store[filled] = py[k]
                per[mm] += 1
                filled += 1
                kept += 1
        print(f"{pool}: {n} -> kept {kept} (running {per})", flush=True)
    X = x_mm[:filled]
    Y = y_store[:filled]
    del x_mm
    os.remove(tmp) if os.path.exists(tmp) else None
    np.savez_compressed(args.out, x=X, y=Y)
    print(f"wrote {args.out}: x {X.shape} y {Y.shape} {dict(enumerate(per))}")


if __name__ == "__main__":
    main()