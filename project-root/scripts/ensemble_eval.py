import argparse
import json
import os
import sys

import numpy as np
import tensorflow as tf

if os.environ.get("TRAIN_CPU"):
    tf.config.set_visible_devices([], "GPU")
    print("RUNNING ON CPU (Metal disabled by TRAIN_CPU=1)", flush=True)
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

CLASS_NAMES = ["still", "walk", "run", "bike", "car", "bus", "train", "subway"]
SHL_DIR = "datasets/processed/shl2026"
HTC_DIR = "datasets/processed/htc"

chan = {"lacc": slice(0, 3), "gyr": slice(3, 6), "mag": slice(6, 9)}


def shl_inputs(x):
    return {
        k + "_input": x[:, :, i : i + 1]
        for i, k in [(0, "laccx"), (1, "laccy"), (2, "laccz"), (3, "gyrx"), (4, "gyry"), (5, "gyrz"),
                     (6, "magx"), (7, "magy"), (8, "magz")]
    }


def htc_to_model(x, window):
    start = (x.shape[1] - window) // 2
    x = x[:, start : start + window, :]
    return x[:, :, [3, 4, 5, 6, 7, 8, 9, 10, 11]]


def perwin_norm(x, meta, clip):
    floor = np.asarray(meta["floor"], dtype=np.float32)
    xn = np.zeros_like(x)
    np.subtract(x, x.mean(axis=1, keepdims=True), out=xn)
    sd = x.std(axis=1, keepdims=True)
    np.maximum(sd, floor[None, None, :], out=sd)
    np.divide(xn, sd, out=xn)
    if clip:
        np.clip(xn, -clip, clip, out=xn)
    return xn


def global_norm(x, meta, clip):
    x = (x - np.asarray(meta["shift"], np.float32)) / np.asarray(meta["scale"], np.float32)
    return np.clip(x, -clip, clip)


def load_and_norm(meta, name, x, y, window):
    return _norm(x, meta, window)


def main(exp_dirs) -> None:
    models = []
    metas = []
    for e in exp_dirs:
        meta = json.load(open(os.path.join(e, "metrics.json")))
        m = tf.keras.models.load_model(os.path.join(e, "best.h5"))
        models.append(m)
        metas.append((e, meta))
        print(f"loaded {e}: mode={meta['norm_stats'].get('mode')} mask={meta.get('mask_channels')}")

    window = models[0].inputs[0].shape[1]

    def predict_ensemble(x, y):
        probs = []
        for m, (e, meta) in zip(models, metas):
            xn = _norm(x, meta, window)
            p = m.predict(shl_inputs(xn), batch_size=1024, verbose=0)
            probs.append(p)
        prob = np.mean(np.stack(probs), axis=0)
        return prob.argmax(axis=1), (y if y.ndim == 1 else y.argmax(axis=1))

    def _norm(x, meta, window):
        x = np.asarray(x, dtype=np.float32)
        if x.shape[1] == 500:
            x = x[:, ::2]
        norm = meta["norm_stats"]
        clip = float(norm.get("clip", 3.0))
        mode = norm.get("mode", "global")
        if mode == "perwin":
            xn = perwin_norm(x, norm, clip)
        elif "shift" in norm:
            xn = global_norm(x, norm, clip)
        else:
            xn = np.clip((x - x.mean(axis=1, keepdims=True)) / np.maximum(x.std(axis=1, keepdims=True), 1e-6), -10, 10)
        mask = set(meta.get("mask_channels", []))
        if mask:
            for g, sl in chan.items():
                if g not in mask:
                    xn[:, :, sl] = 0.0
        return xn

    report = {}
    all_true, all_pred = [], []
    for p in ["Bag", "Hand", "Hips", "Torso"]:
        d = np.load(f"{SHL_DIR}/{p}.npz")
        pred, true = predict_ensemble(d["x"], d["y"])
        _gc(report, f"SHL_{p}", true, pred)
        all_true.append(true); all_pred.append(pred)
    for hname, hd in [("HTC_test", "test.npz")]:
        h = np.load(f"{HTC_DIR}/{hd}")
        x = htc_to_model(h["x"], window)
        pred, true = predict_ensemble(x, h["y"])
        _gc(report, hname, true, pred)
        all_true.append(true); all_pred.append(pred)

    at = np.concatenate(all_true); ap = np.concatenate(all_pred)
    report["ALL"] = {
        "acc": float(accuracy_score(at, ap)),
        "balanced_acc": float(balanced_accuracy_score(at, ap)),
    }
    out = f"ensemble_{'+'.join(os.path.basename(e) for e in exp_dirs)}.json"
    with open(os.path.join("outputs", out), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nENSEMBLE ALL: acc={report['ALL']['acc']:.3f} "
          f"balanced_acc={report['ALL']['balanced_acc']:.3f} (U2+3 all placements + HTC test)" + "\nWrote " + out)


def _gc(report, name, true, pred):
    acc = accuracy_score(true, pred)
    bal = balanced_accuracy_score(true, pred)
    p, r, f1, s = precision_recall_fscore_support(true, pred, labels=range(8), zero_division=0)
    print(f"{name}: acc={acc:.3f} bal={bal:.3f} bike_f1={f1[3]:.3f} car_f1={f1[4]:.3f}")
    print(classification_report(true, pred, labels=range(8), target_names=CLASS_NAMES, zero_division=0))
    report[name] = {
        "acc": float(acc), "balanced_acc": float(bal),
        "per_class_f1": {c: float(f1[i]) for i, c in enumerate(CLASS_NAMES)},
        "bike_f1": float(f1[3]), "car_f1": float(f1[4]),
        "support": {c: int((true == i).sum()) for i, c in enumerate(CLASS_NAMES)},
        "confusion": confusion_matrix(true, pred, labels=range(8)).tolist(),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Ensemble eval: mean-softmax across listed experiment dirs")
    ap.add_argument("--exps", nargs="+", required=True)
    a = ap.parse_args()
    main(a.exps)