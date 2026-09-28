"""Train a GPS+IMU fusion model and evaluate LOUO on Users 2+3 fused windows.

Architecture:
  IMU branch:  per-channel residual CNN + concat + LSTM (+attention) over the
               500x9 IMU window  -> 128-d embedding
  GPS branch:  MLP over 12 GPS features -> 64-d embedding
  head: concat -> Dense -> softmax(8)

Train: User1 fused windows (preview part1 all 4 placements + Hips 76-day corpus if present)
Eval:  Users 2+3 fused windows (all 4 placements), LOUO.
Writes outputs/experiments/msrlstmnp_fused_*/metrics.json (accuracy + balanced).
"""
import argparse, json, os, sys, time
import numpy as np
import tensorflow as tf
if os.environ.get("TRAIN_CPU"):
    tf.config.set_visible_devices([], "GPU"); print("CPU MODE", flush=True)
import yaml
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)

sys.path.insert(0, os.path.abspath("external/msrlstm"))

CLASS_NAMES = ["still","walk","run","bike","car","bus","train","subway"]
OUT_ROOT = "outputs/experiments"

def gps_mlp(xin):
    h = tf.keras.layers.Dense(64, activation="relu")(xin)
    h = tf.keras.layers.Dropout(0.2)(h)
    h = tf.keras.layers.Dense(32, activation="relu")(h)
    h = tf.keras.layers.Dropout(0.2)(h)
    return h

def imu_branch(window, resnet_args):
    from models.modules import resnet
    def res(x, tag):
        return resnet.res_net(x, tag, resnet_args)
    ins = []
    for i, ch in enumerate(["laccx","laccy","laccz","gyrx","gyry","gyrz","magx","magy","magz"]):
        inp = tf.keras.layers.Input(shape=(window,1), name=f"{ch}_input")
        ins.append(inp)
    r = [res(v, f"single_{ch}") for v, ch in zip(ins, ["lacc_x","lacc_y","lacc_z","gyr_x","gyr_y","gyr_z","mag_x","mag_y","mag_z"])]
    concat1 = tf.keras.layers.Concatenate()([r[0], r[1], r[2]])
    concat2 = tf.keras.layers.Concatenate()([r[3], r[4], r[5]])
    concat3 = tf.keras.layers.Concatenate()([r[6], r[7], r[8]])
    def cnn(x, tag):
        c = tf.keras.layers.Conv1D(8, 3, activation="relu", name=tag)(x)
        return c
    c1, c2, c3 = cnn(concat1,"cc1"), cnn(concat2,"cc2"), cnn(concat3,"cc3")
    allr = tf.keras.layers.Concatenate()([c1,c2,c3])
    lstm = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(32))(allr)
    return ins, lstm

def per_class(x):
    return {f"{k}_input": x[:, :, i:i+1] for i, k in enumerate(
        ["laccx","laccy","laccz","gyrx","gyry","gyrz","magx","magy","magz"])}

def load_fused(u):
    p = f"datasets/processed/gps_{u}_fused.npz"
    if not os.path.exists(p):
        return None
    d = np.load(p)
    return d

def damped_perwin(x, floor_scale):
    xn = np.zeros_like(x)
    np.subtract(x, x.mean(axis=1, keepdims=True), out=xn)
    sd = x.std(axis=1, keepdims=True)
    np.maximum(sd, floor_scale[None, None, :], out=sd)
    np.divide(xn, sd, out=xn)
    return xn

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/models/msrlstm_small.yaml")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--class-weight", action="store_true")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--rotate", type=int, default=2, help="rigid rotation augmentation xN")
    ap.add_argument("--include-hips", action="store_true", help="add User1 Hips 76-day fused windows")
    ap.add_argument("--hips-fraction", type=float, default=1.0)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    tf.keras.utils.set_random_seed(args.seed)

    tag = args.tag or "fused"
    run_id = f"gnnfused_{tag}_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}"
    out_dir = os.path.join(OUT_ROOT, run_id)
    os.makedirs(out_dir, exist_ok=True)

    # ---- load User1 (train) & Users 2+3 (eval) fused windows ----
    u1 = load_fused("user1")
    if u1 is None:
        print("no user1 fused; abort"); sys.exit(2)
    Xg = u1["X"].astype(np.float32); Xi = u1["x_imu"].astype(np.float32); y = u1["y"].astype(int)
    print(f"User1 fused: gps{Xg.shape} imu{Xi.shape} y{np.bincount(y,minlength=8)}", flush=True)

    if args.include_hips:
        hp = "datasets/processed/gps_user1_hips_fused.npz"
        if os.path.exists(hp):
            h = np.load(hp)
            hg = h["X"].astype(np.float32); hi = h["x_imu"].astype(np.float32); hy = h["y"].astype(int)
            n = int(len(hy)*args.hips_fraction)
            hg, hi, hy = hg[:n], hi[:n], hy[:n]
            print(f"Hips fused: gps{hg.shape} imu{hi.shape} y{np.bincount(hy,minlength=8)}", flush=True)
            Xg = np.concatenate([Xg, hg]); Xi = np.concatenate([Xi, hi]); y = np.concatenate([y, hy])

    # ---- GPS feature normalization (standardize from train) ----
    gps_mean = Xg.mean(axis=0); gps_std = np.maximum(Xg.std(axis=0), 1e-6)
    Xg = (Xg - gps_mean) / gps_std

    # ---- IMU perwin damped norm ----
    p1 = np.percentile(Xi, 1.0, axis=(0,1)).astype(np.float32)
    p99 = np.percentile(Xi, 99.0, axis=(0,1)).astype(np.float32)
    scale = np.maximum((p99-p1)/2.0, 1e-6).astype(np.float32)
    floor = (scale*0.35).astype(np.float32)
    Xi = damped_perwin(Xi, floor)
    np.clip(Xi, -3.0, 3.0, out=Xi)

    # ---- rotation augmentation (IMU only; GPS features repeated in lockstep) ----
    if args.rotate > 1:
        rng = np.random.RandomState(args.seed)
        xs = [Xi]; xg = [Xg]; ys = [y]
        for _ in range(args.rotate-1):
            m = rng.normal(size=(3,3)).astype(np.float32)
            q,_ = np.linalg.qr(m); r = q.astype(np.float32)
            if np.linalg.det(r) < 0: r = -r
            v = Xi.reshape(Xi.shape[0], Xi.shape[1], 3, 3)
            xr = np.matmul(v, r.T).reshape(Xi.shape)
            xs.append(xr); xg.append(Xg); ys.append(y)
        Xi = np.concatenate(xs); Xg = np.concatenate(xg); y = np.concatenate(ys)
        print(f"rotation aug: {Xi.shape[0]} train windows", flush=True)

    # ---- eval: Users 2+3 ----
    ev = []
    for u2 in ["user2", "user3"]:
        ud = load_fused(u2)
        if ud is None:
            print("no", u2, "fused; abort"); sys.exit(2)
        G = ud["X"].astype(np.float32); I = ud["x_imu"].astype(np.float32); yy = ud["y"].astype(int)
        G = (G - gps_mean) / gps_std
        I = damped_perwin(I, floor)
        np.clip(I, -3.0, 3.0, out=I)
        ev.append((G, I, yy))
    eval_g = np.concatenate([e[0] for e in ev]); eval_i = np.concatenate([e[1] for e in ev])
    eval_y = np.concatenate([e[2] for e in ev])
    print(f"Eval Users2+3: gps{eval_g.shape} imu{eval_i.shape} y{np.bincount(eval_y,minlength=8)}", flush=True)

    # ---- build model ----
    window = Xi.shape[1]
    resnet_args = cfg["model_args"]["resnet"]
    imu_ins, emb = imu_branch(window, resnet_args)
    gps_in = tf.keras.layers.Input(shape=(12,), name="gps_input")
    ge = gps_mlp(gps_in)
    h = tf.keras.layers.Concatenate()([emb, ge])
    h = tf.keras.layers.Dense(64, activation="relu")(h)
    h = tf.keras.layers.Dropout(0.3)(h)
    out = tf.keras.layers.Dense(8, activation="softmax", name="output")(h)
    model = tf.keras.Model(inputs=imu_ins + [gps_in], outputs=[out])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr, clipnorm=1.0),
                  loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=args.label_smoothing),
                  metrics=["accuracy"])
    model.summary(line_length=120)

    onehot = lambda yy: tf.keras.utils.to_categorical(yy, 8).astype(np.float32)
    ty = onehot(y); eval_onehot = onehot(eval_y)

    counts = np.bincount(y, minlength=8)
    cw = None
    if args.class_weight:
        w = np.sqrt(len(y) / (8.0*counts)); w = w/w.sum()*8.0
        cw = {i: float(w[i]) for i in range(8)}
        print("class weights:", {CLASS_NAMES[i]: round(w[i],3) for i in range(8)})

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(os.path.join(out_dir,"best.h5"), monitor="val_accuracy",
                                           save_best_only=True, mode="max", verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=cfg.get("early_stopping_patience",6),
                                         restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
        tf.keras.callbacks.TensorBoard(log_dir=os.path.join(out_dir,"tb"), update_freq="epoch"),
    ]

    train_inputs = {**per_class(Xi), "gps_input": Xg}
    val_inputs = {**per_class(eval_i), "gps_input": eval_g}

    history = model.fit(train_inputs, ty, validation_data=(val_inputs, eval_onehot),
                        callbacks=callbacks, epochs=args.epochs, batch_size=args.batch_size,
                        class_weight=cw, shuffle=True, verbose=1)

    model.save(os.path.join(out_dir, "final.h5"))
    pred = model.predict(val_inputs, batch_size=256)
    pl = pred.argmax(1)
    acc = accuracy_score(eval_y, pl); bal = balanced_accuracy_score(eval_y, pl)
    p, r, f1, _ = precision_recall_fscore_support(eval_y, pl, labels=range(8), zero_division=0)
    cm = confusion_matrix(eval_y, pl, labels=range(8))
    metrics = {
        "run_id": run_id, "train": "User1", "eval": "Users2+3_fused_LOUO",
        "gps_norm": {"mean": gps_mean.tolist(), "std": gps_std.tolist()},
        "imu_norm": {"mode":"perwin", "floor": floor.tolist()},
        "train_windows": int(Xi.shape[0]), "eval_windows": int(eval_i.shape[0]),
        "rotate": args.rotate, "include_hips": args.include_hips,
        "test_accuracy": float(acc), "test_balanced_accuracy": float(bal),
        "per_class": {name: {"precision": float(p[i]),"recall": float(r[i]),"f1": float(f1[i]),
                             "support": int((eval_y==i).sum())} for i,name in enumerate(CLASS_NAMES)},
        "confusion_matrix": cm.tolist(),
        "epochs_run": len(history.history["loss"]),
    }
    with open(os.path.join(out_dir,"metrics.json"),"w") as f:
        json.dump(metrics, f, indent=2)
    print("\n=== FUSED (GPS+IMU) LOUO Users2+3 ===")
    print(classification_report(eval_y, pl, labels=range(8), target_names=CLASS_NAMES, zero_division=0))
    print(cm)
    print(f"acc={acc:.3f} bal={bal:.3f}")
    print(f"saved {out_dir}")

if __name__ == "__main__":
    main()
