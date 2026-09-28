"""Train a GPS-only transport-mode classifier on User1 GPS windows, evaluate LOUO
on Users 2+3 GPS windows (preview parts 2+3 = the official validation days).

Per-window GPS features are placement-independent; User1 preview (all placements)
+ User1Hips (76 days Hips) give the training corpus, Users 2+3 preview the eval.
Writes outputs/gps_louo_report.json."""
import argparse
import json
import os
import time

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split

LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")

def load(sub, p):
    d = np.load(os.path.join("datasets", "processed", f"gps_{sub}_all.npz".replace("_all", f"{p}")))
    return d["X"].astype(np.float32) if "X_imu" not in d else d["X"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-preview", default="datasets/processed/gps_user1_preview.npz")
    ap.add_argument("--train-hips", default=None)
    ap.add_argument("--val-user2", default="datasets/processed/gps_user2_all.npz")
    ap.add_argument("--val-user3", default="datasets/processed/gps_user3_all.npz")
    ap.add_argument("--model", choices=["hgb", "mlp"], default="hgb")
    ap.add_argument("--out", default=os.path.join(LOG, "gps_louo_report.json"))
    args = ap.parse_args()

    Xtr = []; ytr = []
    d = np.load(args.train_preview)
    Xtr.append(d["X"]); ytr.append(d["y"])
    n1 = len(ytr[-1])
    if args.train_hips:
        d = np.load(args.train_hips)
        Xtr.append(d["X"]); ytr.append(d["y"])
    Xtr = np.concatenate(Xtr); ytr = np.concatenate(ytr)
    Xte = [np.load(args.val_user2)["X"], np.load(args.val_user3)["X"]]
    yte = [np.load(args.val_user2)["y"], np.load(args.val_user3)["y"]]
    Xte = np.concatenate(Xte); yte = np.concatenate(yte)
    n2 = (yte == 2).sum()
    print(f"train GPS={Xtr.shape} labels={np.bincount(ytr,minlength=8)} (preview {n1})")
    print(f"eval  GPS={Xte.shape} labels={np.bincount(yte,minlength=8)}")

    # quick pre-validation split of train for sanity (same-user holdout)
    Xs, _, ys, _ = train_test_split(Xtr, ytr, test_size=0.2, random_state=0, stratify=ytr)

    if args.model == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08,
                                             max_leaf_nodes=31, l2_regularization=0.1,
                                             random_state=0)
    else:
        from sklearn.neural_network import MLPClassifier
        clf = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=60, early_stopping=True,
                            validation_fraction=0.15, random_state=0)
    t0 = time.time()
    clf.fit(Xtr, ytr)
    print(f"trained {args.model} in {(time.time()-t0)/60:.1f} m")

    # sanity on in-user holdout
    sp = clf.predict(Xs)
    print(f"  sanity holdout acc={accuracy_score(ys,sp):.3f} bal={balanced_accuracy_score(ys,sp):.3f}")

    pred = clf.predict(Xte)
    acc = accuracy_score(yte, pred); bal = balanced_accuracy_score(yte, pred)
    p, r, f1, _ = precision_recall_fscore_support(yte, pred, labels=range(8), zero_division=0)
    names = ["still","walk","run","bike","car","bus","train","subway"]
    print(f"\n=== GPS-only LOUO Users2+3: acc={acc:.3f} bal={bal:.3f}")
    print(classification_report(yte, pred, labels=range(8), target_names=names, zero_division=0))
    rep = {
        "model": args.model,
        "train_win": int(Xtr.shape[0]), "eval_win": int(Xte.shape[0]),
        "acc": float(acc), "balanced_acc": float(bal),
        "per_class_f1": {c: float(f1[i]) for i, c in enumerate(names)},
        "confusion": confusion_matrix(yte, pred, labels=range(8)).tolist(),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(rep, f, indent=2)
    print(f"wrote {args.out}")

if __name__ == "__main__":
    main()
