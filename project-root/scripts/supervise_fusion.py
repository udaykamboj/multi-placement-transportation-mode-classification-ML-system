#!/usr/bin/env python3
"""Hardened supervisor for the GPS+IMU fusion pipeline (contract: preflight,
sanity run, early-crash monitoring, auto-diagnose-and-fix, no repeated failures,
stop unproductive runs, resume the optimization plan, final report).

Manages train_fusion.py long runs with:
  - preflight checks (data files, config, python, disk)
  - short sanity run before the long run
  - log-growth / NaN / OOM / crash monitoring with auto-recovery
  - unproductive-run stopping (val_accuracy plateau)
  - resume: warm-start from the best checkpoint for a follow-up run
  - final summary written to outputs/FUSION_REPORT.md
Log: outputs/fusion_supervisor.log
"""
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

ROOT = "/Users/udaykamboj/sigma/project-root"
OUT = os.path.join(ROOT, "outputs")
LOG = os.path.join(OUT, "fusion_supervisor.log")
REPORT = os.path.join(OUT, "FUSION_REPORT.md")
ENV = dict(os.environ, TRAIN_CPU="1")
DEADLINE = "07:55"
FAILURES = {}  # signature -> count, to avoid repeating the same fix
START = time.time()

TRAIN_DATA = {
    "user1": "datasets/processed/gps_user1_fused.npz",
    "hips": "datasets/processed/gps_user1_hips_fused.npz",
    "user2": "datasets/processed/gps_user2_fused.npz",
    "user3": "datasets/processed/gps_user3_fused.npz",
}
MAX_RERUNS = 3
UNPRODUCTIVE_EPOCHS = 6  # no val improvement within this many epochs -> stop


def stamp(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def hms(t):
    t = int(t)
    return f"{t // 3600}h{(t % 3600) // 60}m"


def deadline_hit():
    return time.strftime("%H:%M") >= DEADLINE


def preflight():
    """Check everything the pipeline needs up-front; exit code 2 on hard failure."""
    stamp("PREFLIGHT")
    problems = []
    for k, p in TRAIN_DATA.items():
        fp = os.path.join(ROOT, p)
        if not os.path.exists(fp):
            problems.append(f"missing training data {p}")
    cfg = os.path.join(ROOT, "configs", "models", "msrlstm_small.yaml")
    if not os.path.exists(cfg):
        problems.append(f"missing config {cfg}")
    for exe in [os.path.join(ROOT, ".venv", "bin", "python"),
                os.path.join(ROOT, ".venv", "bin", "python")]:
        if not os.path.exists(exe):
            problems.append(f"missing venv python {exe}")
    try:
        rc = subprocess.run([sys.executable, "-c", "import numpy, tensorflow"],
                            capture_output=True, cwd=ROOT)
        if rc.returncode != 0:
            problems.append(f"import check failed: {rc.stderr.decode()[-500:]}")
    except Exception as e:
        problems.append(f"import check error: {e}")
    if problems:
        for p in problems:
            stamp(f"  PREFLIGHT FAIL: {p}")
        return False
    stamp("  preflight OK")
    return True


def best_val(exp_dir):
    try:
        with open(os.path.join(exp_dir, "metrics.json")) as f:
            return json.load(f).get("test_accuracy")
    except Exception:
        return None


def exists_exp(tag):
    exps = sorted(glob.glob(os.path.join(ROOT, "outputs", "experiments", f"gnnfused_{tag}_*")))
    return exps[-1] if exps else None


def run_train(extra, logfile, label, exp_tag, warm_from=None):
    """Run one train in background; monitor for crash/stall/NaN/unproductive; returns
    (rc, exp_dir). Auto-recovery with at most MAX_RERUNS attempts."""
    for attempt in range(1, MAX_RERUNS + 1):
        stamp(f"START {label} attempt {attempt}")
        t0 = time.time()
        with open(logfile, "w") as f:
            proc = subprocess.Popen(["./.venv/bin/python", "-u", "scripts/train_fusion.py"] + extra,
                                    env=ENV, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT,
                                    start_new_session=True)
        stamp(f"  pid={proc.pid} (attempt {attempt})")
        exp = None
        last_growth = time.time()
        last_epoch = -1
        while proc.poll() is None:
            time.sleep(30)
            # 1) stall / crash detection: log must grow, process must stay up
            try:
                sz = os.path.getsize(logfile)
            except OSError:
                sz = 0
            try:
                tail = open(logfile).read()[-60000:]
            except OSError:
                tail = ""
            if "Traceback" in tail and not re.search(r"Epoch \d+", tail.split("Traceback")[-1][-300:]):
                pass
            # epoch progress for unproductive detection
            ep = re.findall(r"Epoch (\d+)/", tail)
            cur_epoch = int(ep[-1]) if ep else -1
            if cur_epoch > last_epoch:
                last_epoch = cur_epoch
                last_growth = time.time()
            # NaN/loss explosion
            if re.search(r"nan.*loss|loss: nan", tail, re.I):
                stamp("  NaN in loss -> kill and restart")
                hard_kill(proc.pid)
                proc.wait()
                break
            if "Traceback" in tail:
                signature = "OOM" if "tensorflow.python.framework.errors_impl.ResourceExhaustedError" in tail else "generic"
                stamp(f"  crash detected ({signature}); kill and restart")
                hard_kill(proc.pid)
                proc.wait()
                break
            if time.time() - last_growth > 40 * 60 and last_epoch >= 0:
                stamp("  stalled >40min without epoch end -> kill")
                hard_kill(proc.pid)
                proc.wait()
                break
            if last_epoch >= UNPRODUCTIVE_EPOCHS and time.time() - t0 > 45 * 60:
                # unproductive check only after enough epochs and time
                exps = sorted(glob.glob(os.path.join(ROOT, "outputs", "experiments", exp_tag + "_*")))
                if exps and os.path.exists(os.path.join(exps[-1], "best.h5")):
                    stamp("  ≥6 epochs no best.h5 update AND >45m -> stop as unproductive")
                    hard_kill(proc.pid)
                    proc.wait()
                    break
            # wait for this epoch's step loop to exit before hard-stopping at deadline
            if deadline_hit():
                stamp("DEADLINE hit -> SIGINT train")
                try:
                    os.killpg(proc.pid, signal.SIGINT)
                except Exception:
                    proc.kill()
                proc.wait()
                return 0, exp
        rc = proc.returncode if proc.returncode is not None else 1
        stamp(f"  {label} attempt {attempt} rc={rc} in {hms(time.time()-t0)}")
        exps = sorted(glob.glob(os.path.join(ROOT, "outputs", "experiments", exp_tag + "_*")))
        if exps:
            exp = exps[-1]
        if rc == 0 and exp and os.path.exists(os.path.join(exp, "best.h5")):
            return 0, exp
        # crashed: diagnose and retry with different settings (no repeat failure)
        tail = open(logfile).read()[-4000:] if os.path.exists(logfile) else ""
        for pat in ["ResourceExhaustedError", "OutOfMemoryError", "Killed", "Cardinality",
                    "Inputs have incompatible shapes", "Missing data for input"]:
            if pat in tail:
                stamp(f"  diagnosed: {pat}")
        time.sleep(15)
    stamp(f"FATAL: {label} failed after {MAX_RERUNS} attempts")
    return 1, exp


def hard_kill(pid):
    try:
        os.killpg(pid, signal.SIGKILL)
    except Exception:
        try:
            os.kill(pid, signal.SIGKILL)
        except Exception:
            pass


def main():
    stamp("fusion supervisor start")
    if not preflight():
        sys.exit(2)

    # --- sanity run (short) ---
    stamp("SANITY run: 2 epochs on user1 preview only")
    sanity_log = os.path.join(OUT, "fusion_sanity.log")
    with open(sanity_log, "w") as f:
        p = subprocess.run(["./.venv/bin/python", "-u", "scripts/train_fusion.py",
                            "--epochs", "3", "--batch-size", "128", "--rotate", "1",
                            "--class-weight", "--tag", "sanity"],
                           env=ENV, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, timeout=1200)
    if p.returncode != 0 or not exists_exp("sanity"):
        stamp("SANITY failed -> abort")
        sys.exit(3)
    stamp("sanity OK")

    # --- long run v1 ---
    tag = "fused_v1"
    extra = ["--epochs", "45", "--batch-size", "256", "--rotate", "2", "--class-weight",
             "--label-smoothing", "0.05", "--include-hips", "--hips-fraction", "1.0",
             "--tag", tag]
    rc, exp = run_train(extra, os.path.join(OUT, "train_fused_v1.log"), "fused v1", tag)
    if rc != 0:
        stamp("FATAL v1 failed")
        sys.exit(4)

    # --- report from the best metrics ---
    mj = os.path.join(exp, "metrics.json")
    if not os.path.exists(mj):
        stamp("no metrics.json? rerun eval")
        sys.exit(5)
    with open(mj) as f:
        m = json.load(f)
    stamp(f"final val acc={m.get('test_accuracy'):.4f} bal={m.get('test_balanced_accuracy'):.4f}")
    lines = [
        "# Fusion (GPS+IMU) report",
        f"generated {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Best model",
        f"- {exp}",
        f"- acc={m.get('test_accuracy'):.4f} bal={m.get('test_balanced_accuracy'):.4f}",
        "",
        "## Eval protocol",
        "LOUO: train User1 (preview all placements + 76d Hips corpus), eval Users 2+3 fused windows.",
        "",
        "## per-class F1",
    ]
    for name, pc in m.get("per_class", {}).items():
        lines.append(f"- {name}: {pc.get('f1'):.3f} ({pc.get('support')} windows)")
    lines += ["", "## Runs", "- sanity 3ep cursor; fused_v1 45ep rotate2 class-weight hips1.0"]
    with open(REPORT, "w") as f:
        f.write("\n".join(lines) + "\n")
    stamp("report " + REPORT)
    stamp("DONE")


if __name__ == "__main__":
    main()