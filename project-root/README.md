# Smartphone Transportation-Mode ML Pipeline

Goal: classify **motorcycle vs bicycle vs car** (plus walking/other) from ordinary
smartphone sensors, then detect harsh riding/behavior. Based on the research plan in
`../Detect_Harsh_Driving.md`.

## Status

Datasets in use:

| Dataset | Windows | Rate / dur | Classes | Notes |
|---|---|---|---|---|
| HTC sample (author-provided) | 10 000 × 450 | 12-ch IMU | SHL 8 | 7000/1500/1500 split, **no motorcycle class** |
| SHL-2026 validation | 4 × 28 789 × 500 (100 Hz, 5 s) | Acc/Gyr/Mag 9-ch | SHL 8 | Bag/Hand/Hips/Torso placements; bike & car present |

The SHL-2026 validation set (participant-independent protocol, real-world bike/car
data) is the strongest dataset currently in the pipeline. Full HTC / NOR-TMD /
IEEE DataPort datasets (which add the **motorcycle** class) still require
registration or login — see `datasets/metadata/download_manifest.json`.

## Trained / training

- `msrlstmnp_small_*` — MSRLSTMNP baseline on the HTC sample (window 450).
  Overall acc 0.46, bike F1 0.66, car F1 0.52 (window-level split, weak baseline).
- `msrlstmnp_shl_CPU_Bag-Hand-Hips_valTorso_*` — MSRLSTMNP on SHL, full channel set
  (3 placements train, held-out-placement val). Cross-placement acc 0.49 but
  cross-dataset to HTC collapses (acc 0.18, car F1 0.00): memorizes placements.
- **Best config = gyr-only** (`--mask-channels gyr`). Channel ablation on SHL
  (Torso held out): acc 0.534, bike 0.673, car 0.641; mag-only is noise (bike/car
  F1 ~0.00). See `research/ablation_results_shl.md`.
- **`msrlstmnp_gen_perwin_rot_*` — SHL+HTC combined, gyr-only, per-window norm +
  rotation augmentation (currently best)**. Train SHL Bag/Hand/Hips + HTC windows,
  val = held-out SHL Torso: acc 0.616, balanced 0.614, macro-F1 0.618, bike 0.760,
  car 0.739 (run/bus/subway recovered from ~0 to 0.92/0.32/0.23). Zero-shot HTC:
  acc 0.513, bike 0.752, car 0.495. Earlier global-norm combo run
  `msrlstmnp_shl_htc_gyr_*` scored 0.536 Torso / 0.496 HTC. Full table and
  analysis in `research/shl_results.md`, per-run `cross_dataset.json`.
- `scripts/ablate_shl.py` — ablation queue: class-weight, seeds, held-out
  placement, and channel groups (acc/gyr/mag) → `research/ablation_results_shl.md`.
- `scripts/eval_cross.py` — cross-dataset eval: SHL-trained model on each SHL
  placement and on the HTC sample train/test (center-sliced window; honors the
  training `mask_channels`) → `cross_dataset.json` per experiment.

## LOUO panel results (official-style: User1 train, Users 2+3 eval, all placements)

Recommendation switched: **acc+gyr beats gyr-only** on the leave-one-user-out panel
(mean 0.658 vs ~0.61 for gyr-only); HTC is dropped from the target panel (acc/gyr on
HTC is ~chance). LOUO flags: `--norm-mode perwin --rotate 2 --aug-shift 8
--label-smoothing 0.05 --class-weight --stride 2 --n-clip 3`.

| run | trains | Bag | Hand | Hips | Torso | mean | HTC |
|---|---|---|---|---|---|---|---|
| P1 accgyr `20260926_012037` | User1 4 placements fs4 | 0.719 | 0.569 | 0.630 | 0.654 | 0.643 | 0.323 |
| **P2a fs1 `20260927_000934`** | User1 4 placements fs1 | **0.754** | 0.566 | 0.639 | **0.674** | **0.658** | 0.359 |
| P2b pool s17 `20260927_075700` | fs1 + legacy-SHL pool + Collecty | 0.752 | 0.582 | 0.668 | 0.652 | 0.663 | 0.329 |
| Ensemble P2a+P2b | — | **0.760** | 0.578 | 0.656 | 0.668 | **0.666** | 0.335 |

**Best single model**: `outputs/experiments/msrlstmnp_p2_fs1_accgyr_20260927_000934/best.h5`
(Torso val 0.674). Best overall on SHL panel: the P2a+P2b mean-softmax ensemble
(0.666). Overnight pool+Collecty fine-tune (seed 17, warm start) plateaued at 0.652 —
extra data did not beat the plain fs1 run within the CPU time budget; ensemble added
~+0.008. Full morning numbers + limitation analysis: `outputs/morning_summary.md`.

## Checkpoints

All trained weights are in this repo (`outputs/experiments/<run>/best.h5`). See
[`CHECKPOINTS.md`](CHECKPOINTS.md) for which runs matter (P2a/P2b/seed24 for the
official-style IMU panel; fused v1 is research-only) and how to reproduce the best
ensemble (0.6675) with TTA.

## Important: CPU-only training

`train_shl.py` / `eval_cross.py` run on CPU by default if `TRAIN_CPU=1` is set
(hides the Metal GPU). **DO NOT train on Metal**: tensorflow-metal's LSTM/conv
gradient kernels are numerically unstable on this M4 (loss explodes to 10⁴,
val acc collapses, at any lr/batch type/class-weight/smoothing). The identical
script on CPU trains cleanly. Always:

```bash
export TRAIN_CPU=1   # tf.config.set_visible_devices([], "GPU")
```

## Behavior / harsh-riding branch

`src/behavior/` implements the physics-based event layer from the plan:

- `signal.py` — gravity compensation (complementary filter), spike reject,
  median/EMA smoothing.
- `events.py` — rule-based, speed-adaptive event detector:
  harsh_brake / harsh_accel / sharp_corner / instability / speeding,
  with severity 0..1 and trip aggregation.
- Reference architecture: TeleDrive (`external`-adjacent; MIT, GitHub) 1D-CNN +
  rule hybrid for two-wheelers.

```python
from src.behavior import analyze_trip, summarize
events = analyze_trip(lin_acc, gyro, speed, fs=50.0, heading_axis=2)
summary = summarize(events)
```

## How to reproduce

```bash
# env (already created)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "tensorflow==2.16.2" pandas scipy scikit-learn numpy PyYAML tensorflow-metal

export TRAIN_CPU=1   # REQUIRED on the Apple M4: Metal GPU training is numerically unstable

# HTC sample -> splits
.venv/bin/python src/data/preprocess_htc_sample.py

# train HTC baseline
.venv/bin/python scripts/train_msrlstm.py --config configs/models/msrlstm_small.yaml

# parse SHL zip -> placements npz (source zip deleted already)
.venv/bin/python src/data/parse_shl2026.py

# train on SHL (cross-placement val) — gyr-only best
.venv/bin/python scripts/train_shl.py --train Bag Hand Hips --val Torso --class-weight --stride 2 --mask-channels gyr

# combine SHL + HTC training (current best config: per-window norm + rotation aug)
.venv/bin/python scripts/train_shl.py --train Bag Hand Hips --val Torso --class-weight --stride 2 --mask-channels gyr --include-htc --norm-mode perwin --rotate 2

# ablations + cross-dataset eval
.venv/bin/python scripts/ablate_shl.py
.venv/bin/python scripts/eval_cross.py --exp outputs/experiments/<shl_run>
```

Checkpoints, logs, and metrics are saved to `outputs/experiments/<run_id>/`.

## Notes / limitations

- Repo patches for TF2 are listed in `datasets/metadata/download_manifest.json`.
- HTC windows need `window_size: 450`; SHL uses window 250 (50 Hz).
- SHL acc includes gravity; HTC sample `lacc` is linear acc — cross-dataset
  transfer is distribution-shifted and results are reported as such.
- No motorcycle-class dataset is available yet without registration.
- Next: obtain NOR-TMD/IEEE DataPort data (motorcycle), retrain with a proper
  motorcycle class (drop-in at SHL-class 8, see `research/dataset_acquisition.md`),
  then wire the behavior layer to trip-level scoring.