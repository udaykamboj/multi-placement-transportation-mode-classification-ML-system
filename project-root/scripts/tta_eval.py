#!/usr/bin/env python3
"""TTA (test-time rigid-rotation augmentation) evaluation on the official
IMU-only SHL-2026 validation panel. The models were trained with stochastic
rigid rotations of the sensor triads (per group acc/gyr/mag), so averaging
softmax over N random orthonormal rotations at test time stabilizes the
prediction. Also supports ensembling multiple exp dirs + per-placement output."""
import argparse
import json
import os

import numpy as np
import tensorflow as tf

if os.environ.get("TRAIN_CPU"):
    tf.config.set_visible_devices([], "GPU")
    print("RUNNING ON CPU (Metal disabled by TRAIN_CPU=1)", flush=True)
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report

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


def random_rot(n, seed=0):
    rng = np.random.RandomState(seed)
    rs = []
    for _ in range(n):
        m = rng.normal(size=(3, 3)).astype(np.float32)
        q, _ = np.linalg.qr(m)
        r = q.astype(np.float32)
        if np.linalg.det(r) < 0:
            r = -r
        rs.append(r)
    return rs


def rotate_window(x, r):
    v = x.reshape(x.shape[0], x.shape[1], 3, 3)
    return np.matmul(v, r.T).reshape(x.shape)


def main(exp_dirs, n_tta, seed):
    models, metas = [], []
    for e in exp_dirs:
        meta = json.load(open(os.path.join(e, "metrics.json")))
        m = tf.keras.models.load_model(os.path.join(e, "best.h5"))
        models.append(m)
        metas.append(meta)
        print(f"loaded {e}: mode={meta['norm_stats'].get('mode')} mask={meta.get('mask_channels')}")

    rots = [np.eye(3, dtype=np.float32)] + random_rot(n_tta - 1, seed)
    report = {}
    all_true, all_pred = [], []

    for p in ["Bag", "Hand", "Hips", "Torso"]:
        d = np.load(f"{SHL_DIR}/{p}.npz")
        x = np.asarray(d["x"][:, ::2], dtype=np.float32)  # match P2 250-length
        y = d["y"]
        probs = []
        for r in rots:
            xr = rotate_window(x, r)
            for m, meta in zip(models, metas):
                norm = meta["norm_stats"]
                clip = float(norm.get("clip", 3.0))
                mode = norm.get("mode", "global")
                if mode == "perwin":
                    xn = perwin_norm(xr, np.asarray(norm["floor"], np.float32), clip)
                elif "shift" in norm:
                    xn = global_norm(xr, np.asarray(norm["shift"], np.float32),
                                     np.asarray(norm["scale"], np.float32), clip)
                else:
                    xn = np.clip((xr - xr.mean(axis=1, keepdims=True)) /
                                 np.maximum(xr.std(axis=1, keepdims=True), 1e-6), -10, 10)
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
        print(f"\n--- SHL_{p}: acc={acc:.4f} bal={bal:.4f} (tta x{n_tta})")
        all_true.append(y); all_pred.append(pred)

    at = np.concatenate(all_true); ap = np.concatenate(all_pred)
    report["ALL_OFFICIAL"] = {
        "acc": float(accuracy_score(at, ap)),
        "balanced_acc": float(balanced_accuracy_score(at, ap)),
    }
    print(f"\n=== TTA {n_tta} ALL OFFICIAL: acc={report['ALL_OFFICIAL']['acc']:.4f} "
          f"bal={report['ALL_OFFICIAL']['balanced_acc']:.4f}")
    out = f"tta{n_tta}_" + "+".join(os.path.basename(e) for e in exp_dirs) + ".json"
    with open(os.path.join("outputs", out), "w") as f:
        json.dump(report, f, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", required=True)
    ap.add_argument("--n-tta", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    main(a.exps, a.n_tta, a.seed)