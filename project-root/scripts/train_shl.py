import argparse
import json
import os
import sys
import time

import numpy as np
import tensorflow as tf

if os.environ.get("TRAIN_CPU"):
    tf.config.set_visible_devices([], "GPU")
    print("RUNNING ON CPU (Metal disabled by TRAIN_CPU=1)", flush=True)
import yaml
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

sys.path.insert(0, os.path.abspath("external/msrlstm"))

from models import MSRLSTMNP  # noqa: E402

CLASS_NAMES = ["still", "walk", "run", "bike", "car", "bus", "train", "subway"]
SHL_DIR = "datasets/processed/shl2026"
HTC_DIR = "datasets/processed/htc"
OUT_ROOT = "outputs/experiments"


def per_class_inputs(x):
    # SHL layout: [0:3] acc, [3:6] gyr, [6:9] mag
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


def load_concat(placements, stride=1, prefix="", frame_stride=1):
    xs, ys = [], []
    for p in placements:
        d = np.load(f"{SHL_DIR}/{prefix}{p}.npz")
        xs.append(d["x"][::frame_stride][:, ::stride, :])
        ys.append(d["y"][::frame_stride])
        print(f"  loaded {prefix}{p}: {d['x'].shape} -> {d['x'][::frame_stride][:, ::stride, :].shape}")
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def one_hot(y, n_classes=8):
    out = np.zeros((len(y), n_classes), dtype=np.float32)
    out[np.arange(len(y)), y] = 1.0
    return out


def damped_perwin(x, floor_scale):
    """Damped instance-norm: subtract per-window mean, divide by per-window std
    but floored at `floor_scale` so near-zero (e.g. still) windows don't amplify noise.
    floor_scale shape (C,) from the training set's robust scale."""
    xn = np.zeros_like(x)
    np.subtract(x, x.mean(axis=1, keepdims=True), out=xn)
    sd = x.std(axis=1, keepdims=True)
    np.maximum(sd, floor_scale[None, None, :], out=sd)
    np.divide(xn, sd, out=xn)
    return xn


def stack_rotations(x, y, n, seed, shift=0):
    """Rigid-phone augmentation: for n>=2, append n-1 randomly rotated copies of each
    window (same orthonormal rotation mixes the sensor triads, matching a reoriented
    device). Optionally per-copy time-shift each window by a random integer in [-shift, shift]
    (whole-sample roll, changes the sequence RNN sees while perwin norm stays invariant).
    Seed-fixed so identical preprocess -> identical data."""
    if n < 2:
        return x, y
    rng = np.random.RandomState(seed)
    xs, ys = [x], [y]
    for _ in range(n - 1):
        m = rng.normal(size=(3, 3)).astype(np.float32)
        q, _ = np.linalg.qr(m)
        r = q.astype(np.float32)
        if np.linalg.det(r) < 0:
            r = -r
        v = x.reshape(x.shape[0], x.shape[1], 3, 3)  # (N,W, group[acc|gyr|mag], 3-vector)
        xr = np.matmul(v, r.T).reshape(x.shape)      # v' = R @ v per sample
        if shift:
            W = x.shape[1]
            offs = rng.randint(-shift, shift + 1, size=x.shape[0])
            idx = (np.arange(W)[None, :] - offs[:, None]) % W
            xr = xr[np.arange(x.shape[0])[:, None], idx, :]
        xs.append(xr)
        ys.append(y)
    print(f"rotation augmentation: {n}x dataset ({len(x)} -> {len(x) * n} windows), shift={shift}")
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def train_run(args) -> str:
    """Train MSRLSTMNP on SHL placements; returns out_dir. Reused by ablations."""
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("lr", 1e-3)

    tf.keras.utils.set_random_seed(args.seed)

    tag = args.tag or f"shl_{'-'.join(args.train)}_val{'-'.join(args.val)}"
    run_id = f"msrlstmnp_{tag}_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}"
    out_dir = os.path.join(OUT_ROOT, run_id)
    os.makedirs(out_dir, exist_ok=True)

    train_prefix = "train_" if getattr(args, "train_user1", False) else ""
    if getattr(args, "prebuilt", None):
        train_x = np.load(os.path.join(args.prebuilt, "x.npy"), mmap_mode="r")
        train_y_int = np.load(os.path.join(args.prebuilt, "y.npy"))
        st = np.load(os.path.join(args.prebuilt, "stats.npz"))
        norm_mode = str(st["mode"])
        shift = st["shift"].astype(np.float32)
        scale = st["scale"].astype(np.float32)
        floor = st["floor"].astype(np.float32)
        n_clip = float(st["clip"])
        print(f"prebuilt train from {args.prebuilt}: {train_x.shape} labels={np.bincount(train_y_int, minlength=8)}")
        print(f"Loading val placements:", args.val)
        val_x, val_y_int = load_concat(args.val, stride=args.stride)
        if norm_mode == "perwin":
            val_x = damped_perwin(val_x, floor)
        else:
            np.subtract(val_x, shift, out=val_x)
            np.divide(val_x, scale, out=val_x)
        np.clip(val_x, -n_clip, n_clip, out=val_x)
        if getattr(args, "mask_channels", None):
            groups = {"lacc": slice(0, 3), "gyr": slice(3, 6), "mag": slice(6, 9)}
            drop = [sl for g, sl in groups.items() if g not in args.mask_channels]
            for sl in drop:
                val_x[:, :, sl] = 0.0
        print(f"per-window damped instance norm: floor={floor} clip={n_clip} (from prebuilt stats)")
    else:
        print(f"Loading train placements: {args.train} (file prefix '{train_prefix}', frame_stride={getattr(args, 'frame_stride', 1)})")
        train_x, train_y_int = load_concat(args.train, stride=args.stride, prefix=train_prefix,
                                           frame_stride=getattr(args, "frame_stride", 1))
        print("Loading val placements:", args.val)
        val_x, val_y_int = load_concat(args.val, stride=args.stride)
        print(f"  stride={args.stride} -> window {train_x.shape[1]}")

        if getattr(args, "extra_pool", None):
            d = np.load(args.extra_pool)
            px = d["x"][:, ::args.stride, :].astype(np.float32)
            py = d["y"].astype(int)
            print(f"  appended pool {args.extra_pool}: {d['x'].shape} -> {px.shape} labels={np.bincount(py, minlength=8)}")
            train_x = np.concatenate([train_x, px], axis=0)
            train_y_int = np.concatenate([train_y_int, py], axis=0)

        if getattr(args, "include_htc", False):
            window = train_x.shape[1]
            d = np.load(f"{HTC_DIR}/train.npz")
            hx = np.asarray(d["x"][:, :, [3, 4, 5, 6, 7, 8, 9, 10, 11]], np.float32)
            s = (hx.shape[1] - window) // 2
            hx = hx[:, s : s + window]
            hy = d["y"].argmax(axis=1).astype(int)
            print(f"  appended HTC train: {hx.shape} labels={np.bincount(hy, minlength=8)}")
            train_x = np.concatenate([train_x, hx], axis=0)
            train_y_int = np.concatenate([train_y_int, hy], axis=0)

        if getattr(args, "rotate", 1) > 1:
            train_x, train_y_int = stack_rotations(train_x, train_y_int, args.rotate, seed=args.seed,
                                                   shift=getattr(args, "aug_shift", 0) or 0)

        # robust per-channel normalization using train stats only (bounded, matches HTC's tame range)
        p1 = np.percentile(train_x, 1.0, axis=(0, 1)).astype(np.float32)
        p99 = np.percentile(train_x, 99.0, axis=(0, 1)).astype(np.float32)
        scale = np.maximum((p99 - p1) / 2.0, 1e-6).astype(np.float32)
        shift = ((p99 + p1) / 2.0).astype(np.float32)
        norm_mode = getattr(args, "norm_mode", "global")
        floor = (scale * getattr(args, "norm_floor_ratio", 0.35)).astype(np.float32)
        if norm_mode == "perwin":
            train_x = damped_perwin(train_x, floor)
            val_x = damped_perwin(val_x, floor)
            print(f"per-window damped instance norm: floor={floor} clip={getattr(args,'n_clip',3.0)}")
        else:
            np.subtract(train_x, shift, out=train_x)
            np.divide(train_x, scale, out=train_x)
            np.subtract(val_x, shift, out=val_x)
            np.divide(val_x, scale, out=val_x)
            print(f"train robust stats: shift={shift} scale={scale} clip={getattr(args,'n_clip',3.0)}")
        n_clip = float(getattr(args, "n_clip", 3.0))
        np.clip(train_x, -n_clip, n_clip, out=train_x)
        np.clip(val_x, -n_clip, n_clip, out=val_x)

        if getattr(args, "mask_channels", None):
            groups = {"lacc": slice(0, 3), "gyr": slice(3, 6), "mag": slice(6, 9)}
            keep = [g for g in groups if g in args.mask_channels]
            drop = [sl for g, sl in groups.items() if g not in args.mask_channels]
            print(f"channel ablation: keeping {args.mask_channels}, killing {[g for g in groups]}")
            for sl in drop:
                train_x[:, :, sl] = 0.0
                val_x[:, :, sl] = 0.0

    train_y = one_hot(train_y_int)
    val_y = one_hot(val_y_int)

    counts = np.bincount(train_y_int, minlength=8)
    class_weight = None
    if args.class_weight:
        # sqrt-scaled inverse-frequency to tame extreme minority weights
        w = np.sqrt(len(train_y_int) / (8.0 * counts))
        w = w / w.sum() * 8.0
        class_weight = {i: float(w[i]) for i in range(8)}
        print("class weights:", {CLASS_NAMES[i]: round(w[i], 3) for i in range(8)})

    window_size = train_x.shape[1]
    model = MSRLSTMNP(window_size, cfg["model_args"], cfg.get("datatype", "SHL")).build_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr or cfg["lr"], clipnorm=1.0),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=getattr(args, "label_smoothing", 0.0)),
        metrics=["accuracy"],
    )
    if getattr(args, "load", None):
        model.load_weights(args.load)
        print(f"warm-started weights from {args.load}")
    model.summary(line_length=120)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(out_dir, "best.h5"),
            monitor="val_accuracy",
            verbose=1,
            save_best_only=True,
            mode="max",
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=cfg["early_stopping_patience"], restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1
        ),
        tf.keras.callbacks.TensorBoard(log_dir=os.path.join(out_dir, "tb"), update_freq="epoch"),
    ]

    history = model.fit(
        per_class_inputs(train_x),
        train_y,
        validation_data=(per_class_inputs(val_x), val_y),
        callbacks=callbacks,
        epochs=args.epochs or cfg["epochs"],
        batch_size=args.batch_size or cfg["batch_size"],
        class_weight=class_weight,
        shuffle=True,
        verbose=1,
    )

    model.save(os.path.join(out_dir, "final.h5"))

    pred = model.predict(per_class_inputs(val_x), batch_size=args.batch_size or cfg["batch_size"])
    pred_labels = pred.argmax(axis=1)

    acc = accuracy_score(val_y_int, pred_labels)
    bal_acc = balanced_accuracy_score(val_y_int, pred_labels)
    cm = confusion_matrix(val_y_int, pred_labels, labels=range(8))
    p, r, f1, _ = precision_recall_fscore_support(val_y_int, pred_labels, labels=range(8), zero_division=0)

    metrics = {
        "run_id": run_id,
        "config": cfg,
        "train_placements": args.train,
        "train_subject": "User1" if getattr(args, "train_user1", False) else "Users2+3",
        "val_placement": args.val,
        "seed": args.seed,
        "class_weight": bool(args.class_weight),
        "mask_channels": list(getattr(args, "mask_channels", None) or []),
        "include_htc": bool(getattr(args, "include_htc", False)),
        "norm_mode": norm_mode,
        "rotate": int(getattr(args, "rotate", 1)),
        "test_accuracy": float(acc),
        "test_balanced_accuracy": float(bal_acc),
        "per_class": {
            name: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]), "support": int((val_y_int == i).sum())}
            for i, name in enumerate(CLASS_NAMES)
        },
        "confusion_matrix": cm.tolist(),
        "epochs_run": len(history.history["loss"]),
        "norm_stats": {"mode": norm_mode, "shift": shift.tolist(), "scale": scale.tolist(), "floor": floor.tolist(), "clip": n_clip},
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== CLASSIFICATION REPORT (val placement) ===")
    print(classification_report(val_y_int, pred_labels, labels=range(8), target_names=CLASS_NAMES, zero_division=0))
    print("=== CONFUSION MATRIX ===")
    print(cm)
    print("\nFocused:")
    for c in ["bike", "car"]:
        print(f"  {c}: F1={f1[CLASS_NAMES.index(c)]:.4f}")
    print(f"Saved experiment to {out_dir}")
    return out_dir


def main(args):
    train_run(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MSRLSTMNP on SHL-2026 placements")
    parser.add_argument("--config", default="configs/models/msrlstm_small.yaml")
    parser.add_argument("--train", nargs="+", default=["Bag", "Hand", "Hips"])
    parser.add_argument("--val", nargs="+", default=["Torso"], help="held-out placements from the validation set (Users 2+3)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--class-weight", action="store_true")
    parser.add_argument("--tag", default=None)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--n-clip", type=float, default=3.0, help="clip robust-normalized inputs to [-n_clip, n_clip]")
    parser.add_argument(
        "--mask-channels",
        nargs="*",
        choices=["lacc", "gyr", "mag"],
        default=None,
        help="only these sensor groups survive (others zeroed). e.g. --mask-channels gyr",
    )
    parser.add_argument("--include-htc", action="store_true", help="also append HTC train windows to the training set")
    parser.add_argument("--extra-pool", type=str, default=None,
                        help="npz (x,y same schema as train, full 100 Hz windows) appended to training set, stride-subsampled like placements")
    parser.add_argument("--train-user1", action="store_true",
                        help="load TRAIN placements from train_{P}.npz (User 1) instead of {P}.npz (Users 2+3)")
    parser.add_argument("--frame-stride", type=int, default=1,
                        help="subsample training Frames by this factor (User1 train has ~784k frames; 1 = all)")
    parser.add_argument("--norm-mode", choices=["global", "perwin"], default="global",
                        help="global = per-channel robust min-max; perwin = damped per-window (instance) norm")
    parser.add_argument("--norm-floor-ratio", type=float, default=0.35,
                        help="perwin damping floor = ratio x robust per-channel scale (0.35 default)")
    parser.add_argument("--aug-shift", type=int, default=0,
                        help="per-copy time-shift bound (samples) added to rotation augmentation (0 = off)")
    parser.add_argument("--rotate", type=int, default=1,
                        help="rigid 3D rotation augmentation: dataset x N (1 = off)")
    parser.add_argument("--prebuilt", type=str, default=None,
                        help="directory of scripts/prepare_data.py output (x.npy/y.npy/stats.npz); "
                             "train entirely from the prebuilt memmap (skips load/rotate/norm/mask)")
    parser.add_argument("--load", type=str, default=None,
                        help="path to a best.h5 to warm-start weights (fine-tune / resume)")
    main(parser.parse_args())