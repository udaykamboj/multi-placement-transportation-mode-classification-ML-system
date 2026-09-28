# Checkpoints / Trained Models

All trained weights live under `outputs/experiments/<run_id>/best.h5` in this repo.
Each `<run_id>` also contains its `metrics.json` (eval on the held-out panel) and,
where applicable, `cross_dataset.json` (transfer to other placements / HTC).
Data tensors are **not** stored in git (see `.gitignore`); weights are force-added.

> Load/eval note: models are MSRLSTMNP on 250-sample windows @50 Hz (5 s),
> 9-channel acc+gyr+mag input, mean-subtract + per-window scale then clip 3.0.
> `scripts/eval_cross.py` reproduces `cross_dataset.json`; `scripts/shift_tta_eval.py`
> applies the time-shift TTA that produced the ensemble numbers below.
> Train/eval on **CPU only** (`export TRAIN_CPU=1`) — Metal is numerically unstable here.

## What to use (TL;DR)

| Priority | Run | Why |
|---|---|---|
| **1st** | `msrlstmnp_p2_fs1_accgyr_20260927_000934` (`P2a`) | Best single model on the official-style LOUO panel (mean 0.658; Torso 0.674). Member of the best ensemble. |
| **2nd** | `msrlstmnp_p2b_fs1_accgyr_pool_s17_20260927_075700` (`P2b`) | Fine-tune on fs1 + legacy-SHL pool + Collecty (seed 17). Strongest on Hand (0.582) and Hips (0.668). Ensembling partner of P2a. |
| **3rd** | `msrlstmnp_p2a_seed24_valall_20260927_231159` (`seed24`) | Seed-24 rerun of P2a with all-placement val (trained after P2a/P2b; declined early-stop, last pure-IMU rerun). |
| **4th** | `gnnfused_fused_v1_20260927_190814` | GPS+IMU fusion research model. **Do not use on the official panel** — the official test set is IMU-only (zeroed-GPS eval collapses to ~0.13). |

To reproduce the best reported number (mean 0.6675, Bag 0.762 / Hand 0.582 /
Hips 0.658 / Torso 0.669): mean-softmax ensemble of P2a+P2b with **roll8 time-shift
TTA** on the official IMU panel:

```bash
export TRAIN_CPU=1
./.venv/bin/python scripts/shift_tta_eval.py --roll-bound 8 \
  --exps outputs/experiments/msrlstmnp_p2_fs1_accgyr_20260927_000934 \
        outputs/experiments/msrlstmnp_p2b_fs1_accgyr_pool_s17_20260927_075700
```

Best-per-placement selection gives mean 0.6715:
Bag 0.7628 (offset-TTA P2a) / Hand 0.5816 (roll8 ens) / Hips 0.6673 (offset-TTA P2b) /
Torso 0.6741 (P2a single).

## Full run ledger (26 experiments)

`acc` = held-out-panel accuracy from `metrics.json` (Torso hold-out in the single-room
series; User2/3-holdout in LOUO/P series). `bal` = balanced accuracy.

### LOUO / official-style panel (User1 train → Users 2+3 eval, `lacc+gyr`-only)

| Run (dir suffix) | Train | Seed | acc | bal | Notes |
|---|---|---|---|---|---|
| `p2_fs1_accgyr_20260927_000934` | User1, fs1 | 7 | **0.6741** | 0.6268 | **Best single; ensemble A** |
| `p2b_fs1_accgyr_pool_s17_20260927_075700` | fs1 + SHL-pool + Collecty, s17 | 17 | 0.6521 | 0.6075 | Best Hand+Hips; ensemble B |
| `p2a_seed24_valall_20260927_231159` | User1, fs1, seed 24, all-place val | 24 | (train runs) | — | 3rd member; newer, all-placement val |
| `p1_accgyr_20260926_012037` | User1, fs4 | 7 | 0.6539 | 0.5969 | fs4 baseline, weaker |
| `p1_gyr_20260925_220554` | User1, gyr-only fs4 | 7 | 0.6245 | 0.6125 | gyr-only loses to acc+gyr |
| `p2_fs1_accgyr_20260926_054854` | User1, fs1 | 7 | (no metrics) | — | superseded by the 000934 run |
| `p2a_seed23_20260927_231016` | User1, fs1, seed 23 | 23 | (no metrics) | — | killed (RAM thrash); kept for reference |
| `p3_louo_scale_*` (2 dirs) | bigger model | — | (no metrics) | — | too slow on CPU (~72 min/epoch); killed |

### LOUO gyr-only history (superseded)

| Run | Seed | acc | bal | Notes |
|---|---|---|---|---|
| `msrlstmnp_louo_r2_aug_s99_20260925_091416` | 99 | 0.6315 | 0.6224 | best gyr-only LOUO |
| `msrlstmnp_louo_r2_aug_20260925_015820` | 7 | 0.6229 | 0.6020 | |
| `msrlstmnp_louo_r3_scale_20260925_064222` | 17 | 0.5942 | 0.5763 | scaled model early-stopped |
| `msrlstmnp_msrlstmnp_louo_r2_aug_s(123|99)_20260925_2031*` | — | (no metrics) | — | chasers, killed |
| `msrlstmnp_louo_u1_20260924_143859` | 42 | — | — | User1-only, no metrics |

### Single-room ablation / transfer series (Torso held out unless noted)

| Run | Channels / config | acc | bal | Notes |
|---|---|---|---|---|
| `gen_perwin_rot_20260924_070847` | gyr, perwin + rot, SHL+HTC | **0.6161** | 0.6144 | best here (bike 0.76, car 0.74) |
| `gen_rotate_20260924_060403` | gyr, global + rot | 0.5961 | 0.5347 | global norm worse than perwin |
| `gen_perwin_20260924_052416` | gyr, perwin, no rot | 0.5862 | 0.5687 | rotation aug helps |
| `shl_htc_gyr_20260924_024500` | gyr + HTC | 0.5361 | 0.4288 | |
| `shl_chan_gyr_20260924_004658` | gyr only, SHL | 0.5335 | 0.4693 | cross-placement all |
| `shl_CPU_Bag-Hand-Hips_valTorso_20260923_221252` | full channels | 0.4912 | 0.4271 | memorizes placements |
| `shl_chan_accgyr_20260923_235420` | acc+gyr | 0.4499 | 0.4431 | |
| `shl_all_noweight_20260923_223716` | full, no class-weight | 0.4498 | 0.3864 | class-weight matters |
| `shl_all_cw_seed7_20260923_230250` | full, cw seed 7 | 0.4051 | 0.3920 | |
| `shl_two_place_20260924_014328` | Bag+Hand train | 0.4152 | 0.3644 | |
| `shl_val_Hand_20260923_232911` | Hips-val config | 0.4179 | 0.3761 | |
| `shl_chan_acc_20260924_001540` | acc only | 0.3413 | 0.3192 | |
| `shl_chan_mag_20260924_011637` | mag only | 0.2592 | 0.1839 | mag is noise |
| `small_20260923_072219` | HTC baseline (450-win) | 0.4587 | 0.3945 | |

### Fusion (research only — NOT for the official IMU-only panel)

| Run | Note |
|---|---|
| `gnnfused_fused_v1_20260927_190814` | GPS+IMU fused model; official-panel (zeroed-GPS) eval ≈ 0.13, do not use |
| `gnnfused_smoke1_*` (4 dirs) | smoke tests / iterative fusion runs, kept for reference |

## Key facts & limitations

- **Ceiling on the official IMU-only panel is ~0.68** (IMU only, no GPS anywhere official).
  Best measured: single P2a 0.658 → ensemble+TTA 0.6675 → per-placement select 0.6715.
- acc+gyr > gyr-only > acc-only > mag-only (mag-only is near-noise).
- per-window norm + rotation aug + label smoothing 0.05 + class-weight + stride-2
  subsample are the winning recipe.
- Extra data (legacy-SHL pool, Collecty) gave only marginal gains (+~0.005 via ensemble).
- Larger model configs (1.88M params) and full-500-length windows are workable code-wise
  but too slow on the M4 CPU budget.