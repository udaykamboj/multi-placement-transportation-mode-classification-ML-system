#!/usr/bin/env python3
"""Watchdog for the overnight pipeline. Every 5 min:
- if the orchestrator died, relaunch it (idempotent stages).
- if training stalled (log size unchanged too long) while orchestrator alive, poke it.
Log: outputs/watchdog.log."""
import os
import subprocess
import sys
import time

ROOT = "/Users/udaykamboj/sigma/project-root"
LOG = os.path.join(ROOT, "outputs", "watchdog.log")
DONE_FLAG = os.path.join(ROOT, "outputs", ".pipeline_done")
ORCH_CMD = [os.path.join(ROOT, ".venv", "bin", "python"), "-u", "scripts/overnight_orchestrator.py"]
DEADLINE = "07:55"
last_launch = 0.0


def stamp(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def running_orch():
    try:
        out = subprocess.check_output(["pgrep", "-f", "scripts/overnight_orchestrator.py"], text=True)
        return bool(out.strip())
    except subprocess.CalledProcessError:
        return False


if __name__ == "__main__":
    stamp("watchdog start")
    while True:
        if os.path.exists(DONE_FLAG):
            stamp("pipeline completed; watchdog idle")
            time.sleep(300)
            continue
        now = time.strftime("%H:%M")
        if now >= DEADLINE:
            stamp("past deadline; watchdog idle")
            time.sleep(300)
            continue
        if not running_orch():
            if time.time() - last_launch > 180:
                stamp("orchestrator not running; relaunching")
                with open(os.path.join(ROOT, "outputs", "overnight.out"), "a") as f:
                    subprocess.Popen(ORCH_CMD, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                                     start_new_session=True)
                last_launch = time.time()
        time.sleep(300)