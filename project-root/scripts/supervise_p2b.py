#!/usr/bin/env python3
"""P2b chain: waits for legacy pool + P2a eval, then per-seed prepare (pool baked)
+ train + eval. Logs to outputs/p2b_supervisor.log."""
import glob
import json
import os
import subprocess
import sys
import time

ROOT = "/Users/udaykamboj/sigma/project-root"
POOL = os.path.join(ROOT, "datasets", "processed", "shl_legacy", "pool.npz")
LOG = os.path.join(ROOT, "outputs", "p2b_supervisor.log")
ENV = dict(os.environ, TRAIN_CPU="1")
SEEDS = [17, 23, 42]


def stamp(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def run(cmd, logfile, label):
    stamp(f"START {label}")
    t = time.time()
    with open(logfile, "w") as f:
        p = subprocess.run(cmd, env=ENV, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
    stamp(f"END {label} rc={p.returncode} in {(time.time()-t)/60:.1f} m")
    sys.stdout.flush()
    return p.returncode


def wait_for(desc, paths, mins=600):
    stamp(f"waiting for {desc}")
    for _ in range(mins):
        if all(os.path.exists(p) for p in paths):
            return
        time.sleep(30)
    stamp(f"FATAL: timeout waiting for {desc}")
    sys.exit(2)


if __name__ == "__main__":
    wait_for("P2a eval (metrics.json exists)", [
        os.path.join(ROOT, "outputs", "experiments",
                     sorted(glob.glob(os.path.join(ROOT, "outputs", "experiments",
                         "msrlstmnp_p2_fs1_accgyr_*")), key=os.path.getmtime).pop(0),
                     "metrics.json")], mins=2400)
    wait_for("legacy pool", [POOL], mins=600)
    for seed in SEEDS:
        tag = f"p2b_fs1_accgyr_pool_s{seed}"
        pre = os.path.join(ROOT, "datasets", "processed", "prebuilt", tag)
        if not os.path.exists(os.path.join(pre, "stats.npz")):
            os.makedirs(pre, exist_ok=True)
            rc = run([
                "./.venv/bin/python", "-u", "scripts/prepare_data.py",
                "--train", "Bag", "Hand", "Hips", "Torso", "--train-user1", "--frame-stride", "1",
                "--stride", "2", "--rotate", "2", "--aug-shift", "8",
                "--norm-mode", "perwin", "--norm-floor-ratio", "0.35", "--n-clip", "3.0",
                "--mask-channels", "lacc", "gyr", "--seed", str(seed),
                "--extra-pool", POOL, "--tag", tag,
            ], os.path.join(ROOT, "outputs", f"{tag}_prep.log"), f"prep seed {seed}")
            if rc != 0:
                stamp(f"FATAL: prep seed {seed} failed")
                sys.exit(2)
        rc = run([
            "./.venv/bin/python", "-u", "scripts/train_shl.py",
            "--prebuilt", pre, "--val", "Torso", "--label-smoothing", "0.05",
            "--class-weight", "--stride", "2", "--n-clip", "3", "--seed", str(seed),
            "--config", "configs/models/msrlstm_small.yaml", "--mask-channels", "lacc", "gyr",
            "--tag", tag, "--epochs", "45",
        ], os.path.join(ROOT, "outputs", f"{tag}_train.log"), f"train seed {seed}")
        if rc != 0:
            stamp(f"FATAL: train seed {seed} failed")
            sys.exit(2)
        exps = sorted(glob.glob(os.path.join(ROOT, "outputs", "experiments", f"msrlstmnp_{tag}_*")))
        if exps:
            exp = os.path.basename(exps[-1])
            run(["./.venv/bin/python", "-u", "scripts/eval_cross.py", "--exp", exp],
                os.path.join(ROOT, "outputs", f"{tag}_eval.log"), f"eval seed {seed}")
            mj = os.path.join(exps[-1], "metrics.json")
            if os.path.exists(mj):
                with open(mj) as f:
                    m = json.load(f)
                stamp(f"seed {seed} val acc={m.get('test_accuracy'):.4f}")
    stamp("P2b ALL SEEDS DONE")