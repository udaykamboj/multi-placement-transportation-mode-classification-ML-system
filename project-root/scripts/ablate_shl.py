import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath("scripts"))

from train_shl import CLASS_NAMES, train_run  # noqa: E402

OUT_ROOT = "outputs/experiments"
RESEARCH = "research"


def summarize_run(out_dir: str) -> dict:
    with open(os.path.join(out_dir, "metrics.json")) as f:
        m = json.load(f)
    per_class = m["per_class"]
    return {
        "run_id": m["run_id"],
        "train": m["train_placements"],
        "val": m["val_placement"],
        "seed": m["seed"],
        "class_weight": m["class_weight"],
        "channels": m.get("channels", "all"),
        "epochs": m["epochs_run"],
        "acc": m["test_accuracy"],
        "bal_acc": m["test_balanced_accuracy"],
        "bike_f1": per_class["bike"]["f1"],
        "car_f1": per_class["car"]["f1"],
        "per_class_f1": {c: per_class[c]["f1"] for c in CLASS_NAMES},
    }


def run_ablation(cfg: dict) -> dict:
    args = SimpleNamespace(
        config="configs/models/msrlstm_small.yaml",
        train=cfg["train"],
        val=cfg["val"],
        epochs=cfg.get("epochs", 20),
        batch_size=cfg.get("batch_size", 1024),
        lr=cfg.get("lr", 5e-4),
        seed=cfg.get("seed", 42),
        class_weight=cfg.get("class_weight", True),
        tag=cfg["tag"],
        stride=cfg.get("stride", 2),
        mask_channels=cfg.get("mask_channels"),
        label_smoothing=0.1,
    )
    out_dir = train_run(args)
    row = summarize_run(out_dir)
    row["tag"] = cfg["tag"]
    row["channels"] = ",".join(cfg.get("mask_channels", ["all"]))
    return row


ABLATIONS = [
    {"tag": "shl_all_noweight", "train": ["Bag", "Hand", "Hips"], "val": "Torso", "class_weight": False, "seed": 42},
    {"tag": "shl_all_cw_seed7", "train": ["Bag", "Hand", "Hips"], "val": "Torso", "class_weight": True, "seed": 7},
    {"tag": "shl_val_Hand", "train": ["Bag", "Hips", "Torso"], "val": "Hand", "class_weight": True, "seed": 42},
    {"tag": "shl_chan_accgyr", "train": ["Bag", "Hand", "Hips"], "val": "Torso", "class_weight": True, "mask_channels": ["lacc", "gyr"]},
    {"tag": "shl_chan_acc", "train": ["Bag", "Hand", "Hips"], "val": "Torso", "class_weight": True, "mask_channels": ["lacc"]},
    {"tag": "shl_chan_gyr", "train": ["Bag", "Hand", "Hips"], "val": "Torso", "class_weight": True, "mask_channels": ["gyr"]},
    {"tag": "shl_chan_mag", "train": ["Bag", "Hand", "Hips"], "val": "Torso", "class_weight": True, "mask_channels": ["mag"]},
    {"tag": "shl_two_place", "train": ["Bag", "Hand"], "val": "Torso", "class_weight": True, "seed": 42, "epochs": 15},
]


def main() -> None:
    os.makedirs(RESEARCH, exist_ok=True)
    results = []
    print(f"{len(ABLATIONS)} ablations queued", flush=True)
    for cfg in ABLATIONS:
        t0 = time.time()
        print(f"\n===== {cfg['tag']} ({time.strftime('%H:%M:%S')}) =====", flush=True)
        row = run_ablation(cfg)
        row["wall_s"] = round(time.time() - t0, 2)
        results.append(row)
        print(f"  acc={row['acc']:.3f} bal={row['bal_acc']:.3f} bike_f1={row['bike_f1']:.3f} "
              f"car_f1={row['car_f1']:.3f} ({row['epochs']}ep {row['wall_s']}s)", flush=True)

    with open(os.path.join(RESEARCH, "ablation_results_shl.json"), "w") as f:
        json.dump(results, f, indent=2)

    hdr = "| run | train | val | seed | cw | channels | ep | acc | bal | bike_f1 | car_f1 |\n|---" + "---|" * 11
    lines = [hdr]
    for r in results:
        lines.append(
            f"| {r['tag']} | {','.join(r['train'])} | {r['val']} | {r['seed']} | {r['class_weight']} | "
            f"{r['channels']} | {r['epochs']} | {r['acc']:.3f} | {r['bal_acc']:.3f} | "
            f"{r['bike_f1']:.3f} | {r['car_f1']:.3f} |"
        )
    with open(os.path.join(RESEARCH, "ablation_results_shl.md"), "w") as f:
        f.write("# SHL-2026 ablation results\n\n" + "\n".join(lines) + "\n")
    print("\nWrote research/ablation_results_shl.{json,md}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", default=None, help="run only these tags")
    a = parser.parse_args()
    if a.only:
        ABLATIONS[:] = [c for c in ABLATIONS if c["tag"] in a.only]
    main()