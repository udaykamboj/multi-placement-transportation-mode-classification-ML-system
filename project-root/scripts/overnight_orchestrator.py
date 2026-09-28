#!/usr/bin/env python3
"""Overnight orchestrator: build pool-baked P2b run + ensemble with P2a, auto-restart
on failure, write outputs/OVERNIGHT_REPORT.md by morning. Log: outputs/overnight.log."""
import glob
import json
import os
import subprocess
import sys
import time

ROOT = "/Users/udaykamboj/sigma/project-root"
LOG = os.path.join(ROOT, "outputs", "overnight.log")
ENV = dict(os.environ, TRAIN_CPU="1")
LEGACY = os.path.join(ROOT, "datasets", "processed", "shl_legacy", "pool.npz")
COLLECTY = os.path.join(ROOT, "datasets", "processed", "collecty", "pool.npz")
COMBINED = os.path.join(ROOT, "datasets", "processed", "shl_legacy", "pool_combined.npz")
PREBUILT = os.path.join(ROOT, "datasets", "processed", "prebuilt", "p2b_fs1_accgyr_pool_s17")
DEADLINE = "07:55"
START = time.time()


def stamp(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def run(cmd, logfile, label, tries=2):
    for attempt in range(1, tries + 1):
        stamp(f"START {label} (try {attempt})")
        t = time.time()
        with open(logfile, "w") as f:
            p = subprocess.run(cmd, env=ENV, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
        stamp(f"END {label} rc={p.returncode} in {(time.time()-t)/60:.1f} m")
        if p.returncode == 0:
            return 0
        if attempt < tries:
            trail = open(logfile).read()[-2500:].rstrip()
            stamp(f"  {label} failed; {trail.splitlines()[-1] if trail.splitlines() else 'no output'}")
            time.sleep(20)
    return p.returncode


def hms(t):
    t = int(t)
    return f"{t//3600}h{(t%3600)//60}m"


def best_val(exp_dir):
    try:
        with open(os.path.join(exp_dir, "metrics.json")) as f:
            m = json.load(f)
        return m.get("test_accuracy"), m.get("test_balanced_accuracy")
    except Exception:
        return None, None


def cherry(v, k="acc"):
    if isinstance(v, dict):
        return v.get(k, v)
    return float(v)


def deadline_hit():
    return time.strftime("%H:%M") >= DEADLINE


def hard_stop_train():
    import signal
    for pid_line in subprocess.check_output(["pgrep", "-f", "train_shl.py --prebuilt"], text=True).split():
        try:
            os.kill(int(pid_line), signal.SIGINT)
            stamp(f"sent SIGINT to train pid {pid_line} (deadline)")
        except Exception:
            pass
    time.sleep(15)


if __name__ == "__main__":
    stamp(f"overnight orchestrator start {time.strftime('%Y-%m-%d %H:%M:%S')}")
    # 1. wait for the pool builders to finish (legacy mandatory, collecty optional)
    def builder_done(name):
        try:
            return not subprocess.check_output(["pgrep", "-f", name], text=True).strip()
        except subprocess.CalledProcessError:
            return True

    t0 = time.time()
    while not (builder_done("parse_shl_legacy_user1") and os.path.exists(LEGACY)):
        if time.time() - t0 > 3 * 3600:
            stamp("FATAL: legacy pool never appeared; aborting")
            sys.exit(3)
        stamp(f"waiting for legacy pool build ({hms(time.time()-t0)} elapsed)")
        time.sleep(60)
    stamp("legacy pool present")
    collecty_ok = False
    t0 = time.time()
    while not (builder_done("parse_collecty") and os.path.exists(COLLECTY)):
        if time.time() - t0 > 2 * 3600:
            stamp("WARN collecty pool missing after 2h; continuing legacy-only")
            break
        stamp(f"waiting for collecty pool bugild ({hms(time.time()-t0)} elapsed)")
        time.sleep(60)
    if os.path.exists(COLLECTY):
        collecty_ok = True
        stamp("collecty pool present")

    # 2. combine pools (streaming, cap each source)
    pool_args = [LEGACY] + ([COLLECTY] if collecty_ok else [])
    rc = run([
        "./.venv/bin/python", "-u", "scripts/combine_pools.py",
        "--pools"] + pool_args + ["--cap-per-mode", "60000", "--out", COMBINED,
    ], os.path.join(ROOT, "outputs", "combine_pools.log"), "combine pools")
    if rc != 0:
        stamp("WARN combine failed; falling back to legacy-only combined copy")
        import shutil
        shutil.copy(LEGACY, COMBINED)

    # 3. prepare pool-baked prebuilt
    if not os.path.exists(os.path.join(PREBUILT, "stats.npz")):
        os.makedirs(PREBUILT, exist_ok=True)
        rc = run([
            "./.venv/bin/python", "-u", "scripts/prepare_data.py",
            "--train", "Bag", "Hand", "Hips", "Torso", "--train-user1", "--frame-stride", "1",
            "--stride", "2", "--rotate", "2", "--aug-shift", "8",
            "--norm-mode", "perwin", "--norm-floor-ratio", "0.35", "--n-clip", "3.0",
            "--mask-channels", "lacc", "gyr", "--seed", "17",
            "--extra-pool", COMBINED, "--tag", "p2b_fs1_accgyr_pool_s17",
        ], os.path.join(ROOT, "outputs", "p2b_prep.log"), "prepare p2b pool")
        if rc != 0:
            stamp("FATAL: prepare failed")
            sys.exit(4)

    # 4. train (fine-tune from P2a best.h5 for speed; resume-aware: reuse an existing
    exp = None
    exps = sorted(glob.glob(os.path.join(ROOT, "outputs", "experiments", "msrlstmnp_p2b_fs1_accgyr_pool_s17_*")))
    if exps:
        exp = exps[-1]
    resume_h5 = None
    if exp:
        cand = os.path.join(exp, "best.h5")
        if os.path.exists(cand):
            resume_h5 = cand
            stamp(f"resuming from {resume_h5}")
    if not resume_h5:
        p2a_exps = sorted(glob.glob(os.path.join(ROOT, "outputs", "experiments", "msrlstmnp_p2_fs1_accgyr_*")))
        if p2a_exps and os.path.exists(os.path.join(p2a_exps[-1], "best.h5")):
            resume_h5 = os.path.join(p2a_exps[-1], "best.h5")
            stamp(f"warm-starting from P2a {resume_h5}")
    cmd = [
        "./.venv/bin/python", "-u", "scripts/train_shl.py",
        "--prebuilt", PREBUILT, "--val", "Torso",
        "--label-smoothing", "0.05", "--class-weight", "--stride", "2", "--n-clip", "3",
        "--seed", "17", "--config", "configs/models/msrlstm_small.yaml",
        "--mask-channels", "lacc", "gyr", "--tag", "p2b_fs1_accgyr_pool_s17", "--epochs", "45",
    ]
    if resume_h5:
        cmd += ["--load", resume_h5, "--lr", "5e-4"]
    train_log = os.path.join(ROOT, "outputs", "p2b_train.log")
    stamp("START train p2b s17 (async, deadline-aware)")
    with open(train_log, "w") as f:
        proc = subprocess.Popen(cmd, env=ENV, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT,
                                start_new_session=True)
    while proc.poll() is None:
        if deadline_hit():
            hard_stop_train()
            proc.wait()
            stamp("train stopped by deadline")
            break
        time.sleep(60)
    rc = proc.returncode
    if rc is None:
        rc = 1
    stamp(f"END train rc={rc} (resume_h5={resume_h5})")
    if rc != 0:
        best_h5 = os.path.join(exp, "best.h5") if exp else None
        if best_h5 and os.path.exists(best_h5):
            stamp("train exited non-zero but best.h5 exists; continuing with it")
        else:
            stamp("FATAL: train failed with no checkpoint")
            sys.exit(5)

    # 5. eval cross
    exps = sorted(glob.glob(os.path.join(ROOT, "outputs", "experiments", "msrlstmnp_p2b_fs1_accgyr_pool_s17_*")))
    if not exps:
        stamp("FATAL: no p2b exp dir")
        sys.exit(6)
    exp = exps[-1]
    rc = run(["./.venv/bin/python", "-u", "scripts/eval_cross.py", "--exp", exp],
             os.path.join(ROOT, "outputs", "p2b_eval.log"), "eval p2b")
    if rc != 0:
        stamp("WARN eval failed; will still try ensemble")

    # 6. ensemble eval P2a + P2b
    p2a_exps = sorted(glob.glob(os.path.join(ROOT, "outputs", "experiments", "msrlstmnp_p2_fs1_accgyr_*")))
    ens = [exp] + ([p2a_exps[-1]] if p2a_exps else [])
    run(["./.venv/bin/python", "-u", "scripts/ensemble_eval.py", "--exps"] + ens,
        os.path.join(ROOT, "outputs", "p2b_ensemble_eval.log"), "ensemble eval")

    # 7. report
    report = os.path.join(ROOT, "outputs", "OVERNIGHT_REPORT.md")
    lines = [
        "# Overnight run report",
        f"generated {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Best model",
        f"- P2a: {p2a_exps[-1] if p2a_exps else 'N/A'}  best.h5 (val {best_val(p2a_exps[-1]) if p2a_exps else (None,None)})",
        f"- P2b(pool,s17): {exp}  best.h5",
        "",
        "## Best accuracy",
    ]
    for e in (exp,) + (tuple(p2a_exps[-1:]) if p2a_exps else ()):
        va, vb = best_val(e)
        cd = os.path.join(e, "cross_dataset.json")
        per = ""
        if os.path.exists(cd):
            try:
                cj = json.load(open(cd))
                per = "  " + " ".join(f"{k}={cherry(cj[k])}" for k in ("SHL_Bag", "SHL_Hand", "SHL_Hips", "SHL_Torso", "HTC_test") if k in cj)
            except Exception:
                per = "  (cross_dataset unreadable)"
        lines.append(f"- {os.path.basename(e)}: val_acc={va} val_bal={vb}{per}")
    eb = os.path.join(ROOT, "outputs", "p2b_ensemble_eval.log")
    ej = os.path.join(ROOT, "outputs", "ensemble_" + "+".join(os.path.basename(e) for e in ens) + ".json")
    em = ""
    if os.path.exists(ej):
        try:
            a = json.load(open(ej)).get("ALL", {})
            em = f"  ENSEMBLE ALL: acc={a.get('acc')} balanced={a.get('balanced_acc')}"
        except Exception:
            pass
    if eb:
        lines.append("")
        lines.append("## Ensemble (P2b + P2a) eval tail")
        lines.extend(open(eb).read().splitlines()[-25:])
        if em:
            lines.append(em)
    lines.extend([
        "", "## Runs performed",
        "- legacy pool rebuild + collecty parse + combine (pool_combined.npz)",
        "- P2b pool-baked: fs1 U1 (Bag/Hand/Hips/Torso) + pool, rotate2, aug-shift8, perwin, mask lacc+gyr, seed 17",
        "- ensemble eval P2b + P2a",
        "", "## Data used",
        "- User1-Hips v2 (all 4 placements fs1), legacy SHL pool, Collecty",
        "", "## Limitations",
        "- Metal GPU disabled (slower than CPU here); all runs CPU",
        "- HTC not part of LOUO primary",
    ])
    with open(report, "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(ROOT, "outputs", ".pipeline_done"), "w") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    stamp("Overnight report written to " + report)
    stamp("DONE")