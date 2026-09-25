# Training Pipeline

Entrypoints: `scripts/train_shl.py`, `scripts/eval_cross.py` (eval), `scripts/ensemble_eval.py`
(mean-softmax ensemble), `scripts/parse_shl_legacy_user1.py` (parse). All run with
`TRAIN_CPU=1` (see `02_environment_and_hosting.md`).

## LOUO training flags (`train_shl.py`)
| Flag | Meaning |
|---|---|
| `--train Bag Hand Hips Torso --train-user1` | use SHL-2026 User1 train npz (all 4 placements) |
| `--frame-stride N` | keep 1 of N frames when building User1 windows (3 for R1, 4 for R2/R3) |
| `--val Torso` | val = **U2+3 Torso** (the locked panel) |
| `--mask-channels gyr` | zero acc+mag after normalization (channel removal, 9-ch layout kept) |
| `--norm-mode perwin` | damped per-window instance norm: (x−μ)/σ, σ floored at 0.35× train-robust-scale; `global` = legacy robust norm |
| `--rotate 2` | rigid 3D rotation augmentation, dataset ×2 (same orthonormal R mixes acc/gyr/mag = reoriented device) |
| `--aug-shift 8` | time-shift augmentation (R2/R3) |
| `--label-smoothing 0.05` | softened CE (R2/R3) |
| `--class-weight` | sqrt scaled inverse-frequency class weights |
| `--include-htc` | merge HTC windows into the train pool |
| `--stride 2` | window stride (train-loader downsample) |
| `--n-clip 3` | z-clip to ±3 |

## Per-class norm stats (R2, `perwin`, from metrics.json)
floor scale = 0.35 × robust scale of the SHL-2026 channel values;
shift/scale vectors and clip=3.0 recorded in each run's `metrics.json` → reproducible.

## Canonical command lines
- R1 (seed 42, killed at peak):
  `--train-user1 --frame-stride 3 --val Torso --mask-channels gyr --norm-mode perwin --rotate 2 --class-weight --include-htc --stride 2 --n-clip 3 --seed 42`
- **R2 (seed 7, best 0.62295)** & chaser seeds 99/123 — same plus
  `--aug-shift 8 --label-smoothing 0.05`, `--frame-stride 4`, epoch-limit 100, patience 10, lr 1e-3.
- **R3 (seed 17, scaled config, running)** — same R2 flags with
  `configs/models/msrlstm_shl_louo_scale.yaml` (window 250, lr 3e-4, epochs 30, patience 8).

## Callbacks & artifacts
ReduceLROnPlateau (lr 3e-4→…; 1e-3 for R2), early stopping (patience 6/8/10), CSV
Logger + TensorBoard, `best.h5` + `metrics.json` (config, norm stats, per-class F1,
confusion matrix, epochs_run) written to `outputs/experiments/<run_id>/`. Run logs in
`outputs/<tag>.log`.

## Seed chaser (ensemble preparation)
`/tmp/queue_seeds.py` (pid 42517, log `outputs/seed_queue_supervisor.log`):
- waits while `pgrep -f "tag louo_r3"` is alive;
- then runs `msrlstmnp_louo_r2_aug_s99` and `msrlstmnp_louo_r2_aug_s123` (R2 command,
  seeds 99/123) sequentially into `outputs/<tag>.log`.
→ After they complete, `scripts/ensemble_eval.py --exps <R2 + seeds>` gives the
mean-softmax ensemble LOUO number (nothing has scored the ensemble yet).

## Discipline
- Every run on TRAIN_CPU=1. No Metal. No standalone TF/Keras scripts.
- Evaluate only on the locked U2+3 panel (+ `eval_cross.py` for placements/HTC);
  never let training straddle the validation subjects.