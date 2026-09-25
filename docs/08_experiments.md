# Experiments (run registry)

Authoritative per-run numbers live in `project-root/outputs/experiments/<run_id>/metrics.json`
(config, norm stats, per-class F1, confusion matrix). Registry below (2026-09-23 → 09-25).
Class order: still walk run bike car bus train subway. All CPU-trained.

## LOUO progression (User1 train → U2+3 val)
| run | seed | config | acc | bal | epoch | notes |
|---|---|---|---|---|---|---|
| `msrlstmnp_louo_u1_20260924_143859` | 42 | base, w450, fs3 | **0.43225** (best val) | — | 17/27 | R1; killed after peak |
| `msrlstmnp_louo_r2_aug_20260925_015820` | 7 | base, w450, lr1e-3 | **0.62295** | 0.6020 | 36/46 | R2; aug-shift+LS0.05, fs4 |
| `msrlstmnp_louo_r3_scale_20260925_064222` | 17 | **scaled**, w250, lr3e-4 | **0.5942** | 0.5762 | 3/11 | R3; early-stopped, lost to R2 |

R2 per-class F1: still 0.628, walk 0.902, run 0.769, bike 0.800, car 0.737,
bus 0.453, train 0.514, **subway 0.014** (collapses to train/still — the rare-mode gap
legacy SHL is meant to fix).

R3 (scaled model) → completed 2026-09-25 06:42: val acc 0.5941 at epoch 3, never
improved through 8 patience epochs → early-stop at 11. **Scaled capacity did NOT beat
the base config on LOUO** (0.5942 vs 0.62295). Per-class F1: still 0.594, walk 0.895,
run 0.930, bike 0.674, car 0.690, bus 0.165, train 0.493, **subway 0.003** (worst-class
collapse persists; still→car confusion grew). Conclusion: the ensemble / rare-mode pool,
not raw capacity, is the lever. R2 (base config) remains the LOUO champion.

## Prior generalization work (val = held-out placement Torso, train = Bag/Hand/Hips [+HTC])
| run | config | acc | bal | bike | car |
|---|---|---|---|---|---|
| `msrlstmnp_shl_CPU_..._20260923_221252` | all-ch | 0.491 | 0.427 | 0.242 | 0.196 |
| `..._shl_all_cw_seed7_...` | seed 7 | 0.405 | 0.392 | 0.233 | 0.234 |
| `..._shl_all_noweight_...` | no cw | 0.450 | 0.386 | 0.180 | 0.291 |
| `..._shl_val_Hand_...` | val=Hand | 0.418 | 0.376 | 0.334 | 0.427 |
| `..._shl_chan_accgyr_...` | acc+gyr | 0.450 | 0.443 | 0.449 | 0.549 |
| `..._shl_chan_acc_...` | acc only | 0.341 | 0.319 | 0.249 | 0.384 |
| `..._shl_chan_gyr_...` | **gyr only** | **0.534** | 0.469 | **0.673** | **0.641** |
| `..._shl_chan_mag_...` | mag only | 0.259 | 0.184 | 0.005 | 0.001 |
| `..._shl_two_place_...` | Bag/Hand | 0.415 | 0.364 | 0.176 | 0.131 |
| `msrlstmnp_shl_htc_gyr_20260924_024500` | +HTC, gyr | 0.536 | 0.429 | 0.722 | 0.726 |
| `msrlstmnp_gen_perwin_20260924_052416` | perwin | 0.586 | 0.569 | 0.762 | 0.695 |
| `msrlstmnp_gen_rotate_20260924_060403` | rotate×2 | 0.596 | 0.535 | 0.793 | 0.637 |
| `msrlstmnp_gen_perwin_rot_20260924_070847` | **perwin+rot** | **0.616** | **0.614** | 0.760 | **0.739**(car) |

Cross-dataset zero-shot HTC (gyr-only models): best combine acc 0.546 / bike 0.752 /
car 0.495 (`perwin_rot`); full-channel collapses 0.175.

## HTC baseline
`msrlstmnp_small_20260923_072219` — 0.459 acc, 0.394 bal (window-level split; weak).

## Key takeaways
1. Per-window norm is the single biggest generalization win (0.536 → 0.616 when combined
   with rotation; bal 0.429 → 0.614); rotation recovered minority classes (run F1 0→0.92).
2. Gyro-only beats every channel mix; mag is noise; acc hurts.
3. LOUO moved 0.43 → 0.62 largely via frame-stride tuning + aug-shift + label smoothing
   (+ bigger epoch budget). R3 now tests capacity (scaled model).
4. Subway is the bleeding wound (0.01 F1) — the legacy-SHL rare-mode pool targets it.

Ensemble: `scripts/ensemble_eval.py` waits on chaser seeds 99 + 123 (R2 config), then
produces the mean-softmax LOUO ensemble — **not yet run**.