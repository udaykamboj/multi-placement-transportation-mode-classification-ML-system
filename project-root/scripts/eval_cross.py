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


def shl_inputs(x):
    return {
        "laccx_input": x[:, :, 0:1],
        "laccy_input": x[:, :, 1:2],
        "laccz_input": x[:, :, 2:3],
        "gyrx_input": x[:, :, 3:4],
        "gyry_input": x[:, :, 4:5],
        "gyrz_input": x[:, :, 5:6],
        "magx_input": x[:, :, 6:7],
        "magy_input": x[:, :, 7:8],
        "magz_input": x[:, :, 8:9],
    }


def htc_to_model(x, window):
    start = (x.shape[1] - window) // 2
    x = x[:, start : start + window, :]
    return x[:, :, [3, 4, 5, 6, 7, 8, 9, 10, 11]]


def main(exp_dir: str) -> None:
    with open(os.path.join(exp_dir, "metrics.json")) as f:
        meta = json.load(f)
    norm = meta["norm_stats"]
    shift = None
    zscale = None
    clip = None
    mode = norm.get("mode", "global")
    if mode == "perwin":
        zscale = None
        floor = np.asarray(norm["floor"], dtype=np.float32)
        clip = float(norm["clip"])
        print(f"norm mode perwin: floor={floor} clip={clip}")
    elif "shift" in norm:
        shift = np.asarray(norm["shift"], dtype=np.float32)
        zscale = np.asarray(norm["scale"], dtype=np.float32)
        clip = float(norm["clip"])
    else:
        zscale = np.asarray(norm["std"], dtype=np.float32)
        clip = float(norm.get("z_clip", 10.0))
    model = tf.keras.models.load_model(os.path.join(exp_dir, "best.h5"))
    window = model.inputs[0].shape[1]
    print(f"loaded {exp_dir}: window={window}, norm std={zscale}")

    chan = {"lacc": slice(0, 3), "gyr": slice(3, 6), "mag": slice(6, 9)}
    mask = set(meta.get("mask_channels", []))
    kill = [sl for g, sl in chan.items() if mask and g not in mask]
    if kill:
        print(f"model trained with {sorted(mask)}; zeroing {[k for k in chan if k not in mask]} at eval")
    report = {"trained_on": meta["train_placements"], "model": meta["run_id"]}

    def run_split(name, x, y_raw, inputs_fn, zscore=True):
        x = np.asarray(x, dtype=np.float32)
        if zscore:
            if mode == "perwin":
                xn = np.zeros_like(x)
                np.subtract(x, x.mean(axis=1, keepdims=True), out=xn)
                sd = x.std(axis=1, keepdims=True)
                np.maximum(sd, floor[None, None, :], out=sd)
                np.divide(xn, sd, out=xn)
                x = xn
            else:
                if shift is not None:
                    np.subtract(x, shift, out=x)
                np.divide(x, zscale, out=x)
            np.clip(x, -clip, clip, out=x)
        for sl in kill:
            x[:, :, sl] = 0.0
        pred = model.predict(inputs_fn(x), batch_size=1024, verbose=0).argmax(axis=1)
        true = y_raw if y_raw.ndim == 1 else y_raw.argmax(axis=1)
        acc = accuracy_score(true, pred)
        bal = balanced_accuracy_score(true, pred)
        p, r, f1, _ = precision_recall_fscore_support(true, pred, labels=range(8), zero_division=0)
        report[name] = {
            "acc": float(acc),
            "balanced_acc": float(bal),
            "per_class_f1": {c: float(f1[i]) for i, c in enumerate(CLASS_NAMES)},
            "bike_f1": float(f1[3]),
            "car_f1": float(f1[4]),
            "support": {c: int((true == i).sum()) for i, c in enumerate(CLASS_NAMES)},
            "confusion": confusion_matrix(true, pred, labels=range(8)).tolist(),
        }
        print(f"\n--- {name}: acc={acc:.3f} bal={bal:.3f} bike_f1={report[name]['bike_f1']:.3f} "
              f"car_f1={report[name]['car_f1']:.3f}")
        print(classification_report(true, pred, labels=range(8), target_names=CLASS_NAMES, zero_division=0))

    # same-domain eval on unseen SHL placements (Training: val=held out + remaining placements)
    for p in ["Bag", "Hand", "Hips", "Torso"]:
        d = np.load(f"{SHL_DIR}/{p}.npz")
        run_split(f"SHL_{p}", d["x"][:, ::2], d["y"], shl_inputs)

    # cross-dataset: HTC sample (map 12ch -> 9ch SHL order, center-slice window)
    for hname, hd in [("HTC_test", "test.npz"), ("HTC_train", "train.npz")]:
        h = np.load(f"{HTC_DIR}/{hd}")
        run_split(hname, htc_to_model(h["x"], window), h["y"], shl_inputs)

    with open(os.path.join(exp_dir, "cross_dataset.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("\nWrote cross_dataset.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-dataset evaluation of a trained SHL model")
    parser.add_argument("--exp", required=True, help="experiment dir under outputs/experiments/")
    main(parser.parse_args().exp)