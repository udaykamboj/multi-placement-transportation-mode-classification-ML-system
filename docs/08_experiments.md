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
not raw capacity, is the lever. R2 (base config) remains the prior LOUO champion.

## P1 channel test (2026-09-25, fs4, no-HTC, seed 7, all-placement eval)
| run | channels | Bag | Hand | Hips | Torso | mean acc | HTC_test |
|---|---|---|---|---|---|---|---|
| `p1_gyr` | gyr only | 0.590 | 0.591 | 0.670 | 0.625 | 0.619 | 0.512 |
| `p1_accgyr` | acc+gyr | **0.719** | 0.569 | 0.630 | **0.654** | **0.643** | 0.323 |

Verdict: **acc+gyr for LOUO.** It lifts the domain-transfer pain points across
placements: Bag car 0.49→0.80, bus 0.40→0.66, **subway 0.02→0.38**; Hips/Torso hold.
Caveats on record: gyr wins Hand and balanced-acc (0.626 vs 0.610); acc+gyr craters on
HTC (0.512→0.323) — an over-index-on-SHL-2026 effect that the cross-device legacy pool
(+Collecty) is the direct antidote for. Channels frozen for P2: **acc+gyr, mag masked,
HTC dropped**.

## P2 (active, 2026-09-25 22:05 UTC —)
| run | seed | config | status |
|---|---|---|---|
| `p2_fs1_accgyr` | 7 | acc+gyr, **fs1 full data**, rotatex2+shift, R2 aug/LS/cw, no pool | prep → train → eval |
| `p2b_*` (planned) | 17, 23, 42 | + legacy-SHL pool (+Collecty) | queued |
| | | | |

P2 trains from a disk-backed memmap (see below). **RAM headroom discovered this
session: the machine has 16 GB (OS swap is ~34 GB).** Full-data (fs1 x rotate2 =
1.57M windows ≈ 14 GB in float32) cannot be materialized in RAM the way P1 did;
`scripts/prepare_data.py` streams/rotates/normalizes into an on-disk memmap in
~4 chunks and `train_shl.py --prebuilt <dir>` trains from it (lazy page-in, RSS
~5-7 GB). Data compute is byte-identical to the in-RAM path (RNG journal parity
verified to 0.0 max diff). Prep time ≈ 25 min for fs1+rotate2.

Confidence-ordered IMU levers to the 80% target (this machine's memory budget is
now a first-class planning input): fs1 full User1 → legacy pool (bus/train/
subway diversity) → Collecty (cross-user) → 3-5 seed ensemble → test-time adapt.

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
2. On LOUO, **acc+gyr beats gyr-only** (P1, 0.643 vs 0.619 mean acc). The older
   "gyr-only wins" line held only for in-domain placement generalization (Train U2+3),
   not for cross-subject transfer — the channel choice was a carry-over until P1 tested it.
   Mag is noise; HTC is unverifiable (raw gone) → dropped from P2.
3. LOUO moved 0.43 → 0.62 via frame-stride tuning + aug-shift + label smoothing;
   P2 resets the baseline with **fs1 (all User1 windows)** + acc+gyr.
4. Subway is the bleeding wound (0.01–0.38 F1) — legacy-SHL pool (40 h User1 subways)
   + Collecty target it.

Ensemble: `scripts/ensemble_eval.py` averaged runs; P2's seed family will seed the
mean-softmax LOUO ensemble (R2-family seeds were superseded by P1/P2 decisions).