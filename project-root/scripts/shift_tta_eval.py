#!/usr/bin/env python3
"""Test-time time-shift TTA on the official IMU-only SHL-2026 validation panel.

P2/P3 models were trained with `aug-shift 8`: during rotation augmentation each
copy is time-shifted by a random offset in [-8, 8] samples. At test time we
average softmax over several sub-window start offsets (and/or a small roll)
drawn from the 500-length official window, which keeps inputs in-distribution
(unlike full 3D rotations, which broke the axis-tuned resnet).

Two offset modes:
  --mode offsets : subsample the 500-length window with start = 2*k for k in ranges
  --mode roll    : perwin-subsample then circularly roll by k in +/- bound
"""
import argparse
import json
import os

import numpy as np
import tensorflow as tf

if os.environ.get("TRAIN_CPU"):
    tf.config.set_visible_devices([], "GPU")
    print("RUNNING ON CPU (Metal disabled by TRAIN_CPU=1)", flush=True)
from sklearn.metrics import accuracy_score, balanced_accuracy_score

CLASS_NAMES = ["still", "walk", "run", "bike", "car", "bus", "train", "subway"]
SHL_DIR = "datasets/processed/shl2026"
chan = {"lacc": slice(0, 3), "gyr": slice(3, 6), "mag": slice(6, 9)}


def shl_inputs(x):
    return {
        k + "_input": x[:, :, i : i + 1]
        for i, k in [(0, "laccx"), (1, "laccy"), (2, "laccz"), (3, "gyrx"), (4, "gyry"), (5, "gyrz"),
                     (6, "magx"), (7, "magy"), (8, "magz")]
    }


def perwin_norm(x, floor, clip):
    xn = np.zeros_like(x)
    np.subtract(x, x.mean(axis=1, keepdims=True), out=xn)
    sd = np.maximum(x.std(axis=1, keepdims=True), floor[None, None, :])
    np.divide(xn, sd, out=xn)
    if clip:
        np.clip(xn, -clip, clip, out=xn)
    return xn


def global_norm(x, shift, scale, clip):
    np.subtract(x, shift, out=x)
    np.divide(x, scale, out=x)
    if clip:
        np.clip(x, -clip, clip, out=x)
    return x


def main(exp_dirs, offsets, roll_bound):
    models, metas = [], []
    for e in exp_dirs:
        meta = json.load(open(os.path.join(e, "metrics.json")))
        m = tf.keras.models.load_model(os.path.join(e, "best.h5"))
        models.append(m)
        metas.append(meta)
        print(f"loaded {e}: mode={meta['norm_stats'].get('mode')} mask={meta.get('mask_channels')}")

    report = {}
    all_true, all_pred = [], []

    for p in ["Bag", "Hand", "Hips", "Torso"]:
        d = np.load(f"{SHL_DIR}/{p}.npz")
        x500 = np.asarray(d["x"], dtype=np.float32)  # 500-length official window
        y = d["y"]

        views = []
        if roll_bound:
            base = x500[:, ::2]
            for k in list(range(-roll_bound, roll_bound + 1, 2)):
                views.append(np.roll(base, k, axis=1))
        else:
            for o in offsets:
                start = o if o >= 0 else 500 + o
                views.append(x500[:, start:start + 500:2])

        probs = []
        for v in views:
            for m, meta in zip(models, metas):
                norm = meta["norm_stats"]
                clip = float(norm.get("clip", 3.0))
                mode = norm.get("mode", "global")
                if mode == "perwin":
                    xn = perwin_norm(v, np.asarray(norm["floor"], np.float32), clip)
                elif "shift" in norm:
                    xn = global_norm(v.copy(), np.asarray(norm["shift"], np.float32),
                                     np.asarray(norm["scale"], np.float32), clip)
                else:
                    xn = np.clip((v - v.mean(axis=1, keepdims=True)) /
                                 np.maximum(v.std(axis=1, keepdims=True), 1e-6), -10, 10)
                mask = set(meta.get("mask_channels", []))
                if mask:
                    for g, sl in chan.items():
                        if g not in mask:
                            xn[:, :, sl] = 0.0
                probs.append(m.predict(shl_inputs(xn), batch_size=512, verbose=0))
        prob = np.mean(np.stack(probs), axis=0)
        pred = prob.argmax(axis=1)
        acc = accuracy_score(y, pred)
        bal = balanced_accuracy_score(y, pred)
        report[f"SHL_{p}"] = {"acc": float(acc), "balanced_acc": float(bal)}
        print(f"\n--- SHL_{p}: acc={acc:.4f} bal={bal:.4f} ({len(views)} views x {len(exp_dirs)} models)")
        all_true.append(y); all_pred.append(pred)

    at = np.concatenate(all_true); ap = np.concatenate(all_pred)
    report["ALL_OFFICIAL"] = {
        "acc": float(accuracy_score(at, ap)),
        "balanced_acc": float(balanced_accuracy_score(at, ap)),
    }
    print(f"\n=== TTA ALL OFFICIAL: acc={report['ALL_OFFICIAL']['acc']:.4f} "
          f"bal={report['ALL_OFFICIAL']['balanced_acc']:.4f}")
    label = f"shift{'o'+'.'.join(map(str, offsets)) if offsets else ('r'+str(roll_bound))}" \
            f"_{'+'.join(os.path.basename(e) for e in exp_dirs)}.json"
    out = os.path.join("outputs", label)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", required=True)
ap.add_argument("--offsets", type=int, nargs="+", default=None,
                help="500-domain start offsets (skip-2 subsample). Default: none.")
ap.add_argument("--roll-bound", type=int, default=0,
                help="if >0, use circular rolls by ±bound (matches training aug-shift) instead of offsets")
a = ap.parse_args()
main(a.exps, a.offsets or [], a.roll_bound)