import argparse
import json
import os
import sys
import time

import numpy as np
import tensorflow as tf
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

DATA_DIR = "datasets/processed/htc"
OUT_ROOT = "outputs/experiments"


def per_class_inputs(x, window_size):
    return {
        "laccx_input": x[:, :, 3:4],
        "laccy_input": x[:, :, 4:5],
        "laccz_input": x[:, :, 5:6],
        "gyrx_input": x[:, :, 6:7],
        "gyry_input": x[:, :, 7:8],
        "gyrz_input": x[:, :, 8:9],
        "magx_input": x[:, :, 9:10],
        "magy_input": x[:, :, 10:11],
        "magz_input": x[:, :, 11:12],
    }


def main(cfg_path: str) -> None:
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    run_id = "msrlstmnp_small_%s" % time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    out_dir = os.path.join(OUT_ROOT, run_id)
    os.makedirs(out_dir, exist_ok=True)

    train = np.load(f"{DATA_DIR}/train.npz")
    val = np.load(f"{DATA_DIR}/val.npz")
    test = np.load(f"{DATA_DIR}/test.npz")

    train_x, train_y = train["x"], train["y"]
    val_x, val_y = val["x"], val["y"]
    test_x, test_y = test["x"], test["y"]

    window_size = cfg["window_size"]
    model_module = getattr(__import__("models"), cfg["model"])
    model = model_module(window_size, cfg["model_args"], cfg["datatype"]).build_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg["lr"]),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    print("Model summary:")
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
        tf.keras.callbacks.TensorBoard(log_dir=os.path.join(out_dir, "tb"), update_freq="epoch"),
    ]

    history = model.fit(
        per_class_inputs(train_x, window_size),
        train_y,
        validation_data=(per_class_inputs(val_x, window_size), val_y),
        callbacks=callbacks,
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        shuffle=True,
        verbose=1,
    )

    model.save(os.path.join(out_dir, "final.h5"))

    pred_y = model.predict(per_class_inputs(test_x, window_size), batch_size=cfg["batch_size"])
    pred_labels = pred_y.argmax(axis=1)
    true_labels = test_y.argmax(axis=1)

    acc = accuracy_score(true_labels, pred_labels)
    bal_acc = balanced_accuracy_score(true_labels, pred_labels)
    cm = confusion_matrix(true_labels, pred_labels)
    p, r, f1, _ = precision_recall_fscore_support(true_labels, pred_labels, zero_division=0)

    metrics = {
        "run_id": run_id,
        "config": cfg,
        "test_accuracy": float(acc),
        "test_balanced_accuracy": float(bal_acc),
        "per_class": {
            name: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i])}
            for i, name in enumerate(CLASS_NAMES)
        },
        "confusion_matrix": cm.tolist(),
        "epochs_run": len(history.history["loss"]),
    }

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== CLASSIFICATION REPORT ===")
    print(classification_report(true_labels, pred_labels, target_names=CLASS_NAMES, zero_division=0))
    print("=== CONFUSION MATRIX ===")
    print(cm)
    print("\nFocused classes:")
    for c in ["bike", "car", "still"]:
        print(f"  {c}: F1={f1[CLASS_NAMES.index(c)]:.4f}")
    print(f"Saved experiment to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MSRLSTM baseline on HTC sample data")
    parser.add_argument("--config", default="configs/models/msrlstm_small.yaml")
    args = parser.parse_args()
    main(args.config)