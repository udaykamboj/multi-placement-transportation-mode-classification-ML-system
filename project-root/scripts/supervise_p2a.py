#!/usr/bin/env python3
"""P2 chain supervisor (repo-local copy; /tmp is unreliable).
Waits for prepare output, trains MSRLSTMNP on the prebuilt memmap, evals.
Logs stamps to outputs/p2_supervisor.log."""
import glob
import json
import os
import subprocess
import sys
import time

ROOT = "/Users/udaykamboj/sigma/project-root"
PREBUILT = os.path.join(ROOT, "datasets", "processed", "prebuilt", "p2_fs1_accgyr")
LOG = os.path.join(ROOT, "outputs", "p2_supervisor.log")
ENV = dict(os.environ, TRAIN_CPU="1")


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


def wait_for_prebuilt():
    stats = os.path.join(PREBUILT, "stats.npz")
    x = os.path.join(PREBUILT, "x.npy")
    stamp(f"waiting for {stats}")
    while not (os.path.exists(stats) and os.path.exists(x)
               and os.path.getsize(x) >= 14000000000):
        time.sleep(30)
    stamp("prepare complete")


if __name__ == "__main__":
    wait_for_prebuilt()
    train_log = os.path.join(ROOT, "outputs", "p2a.log")
    rc = run([
        "./.venv/bin/python", "-u", "scripts/train_shl.py",
        "--train", "Bag", "Hand", "Hips", "Torso", "--train-user1", "--frame-stride", "1",
        "--prebuilt", PREBUILT,
        "--val", "Torso", "--norm-mode", "perwin", "--rotate", "2", "--aug-shift", "8",
        "--label-smoothing", "0.05", "--class-weight", "--stride", "2", "--n-clip", "3",
        "--seed", "7", "--config", "configs/models/msrlstm_small.yaml",
        "--mask-channels", "lacc", "gyr", "--tag", "p2_fs1_accgyr", "--epochs", "45",
    ], train_log, "P2 train")
    if rc != 0:
        stamp("FATAL: train failed, no eval")
        sys.exit(2)
    exps = sorted(glob.glob(os.path.join(ROOT, "outputs", "experiments", "msrlstmnp_p2_fs1_accgyr_*")))
    if not exps:
        stamp("FATAL: no p2 experiment dir found")
        sys.exit(2)
    exp = os.path.basename(exps[-1])
    stamp(f"train done, evaluating {exp}")
    eval_log = os.path.join(ROOT, "outputs", "p2a_eval.log")
    rc = run(["./.venv/bin/python", "-u", "scripts/eval_cross.py", "--exp", exp],
             eval_log, "P2 eval")
    mj = os.path.join(exps[-1], "metrics.json")
    if os.path.exists(mj):
        with open(mj) as f:
            m = json.load(f)
        stamp(f"val metrics: acc={m.get('test_accuracy'):.4f} bal={m.get('test_balanced_accuracy'):.4f}")
    stamp(f"supervisor done rc={rc}")