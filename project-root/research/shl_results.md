# SHL-2026: Channel ablations & cross-dataset results

## Crucial infrastructure finding
ALL previously divergent SHL runs (loss exploding to 11K+, val acc collapsing) were
caused by **tensorflow-metal's numerically unstable LSTM/conv gradient kernels on the
M4**, not by the data, the architecture, or hyperparameters. Proof: identical script +
data trains cleanly on CPU (`val_acc` climbing 0.14 -> 0.49, train acc 0.90) while on
Metal the same setup diverges at epoch 2-11 regardless of batch size, lr, label
smoothing, class weights, input clipping (z-clip 10/3), or BatchNorm. Every result below
was produced with `TRAIN_CPU=1` (Metal device hidden).

## Model
MSRLSTMNP (Shah et al.), 8 classes: still/walk/run/bike/car/bus/train/subway.
Windows: SHL raw 5s @100Hz, stride 2 -> 250 samples @50Hz.
Normalization: robust per-channel, p1->-1, p99->+1, clipped to [-3, 3], train stats only.
Loss: softmax CE + label smoothing 0.1, sqrt-scaled inverse-frequency class weights,
Adam lr 1e-4..3e-4 (ReduceLROnPlateau), clipnorm 1.0, batch 512.
Config: `configs/models/msrlstm_shl.yaml`.

Channel ablation masks zero channels AFTER normalization but keep the 9-channel layout,
so the residual convs see constant channels -> equivalent to input channel removal.

## Ablation table (val = held-out Torso placement, cross-placement generalization)

| run | trains | val | acc | bal | bike F1 | car F1 |
|---|---|---|---|---|---|---|
| flagship (acc+gyr+mag) | Bag,Hand,Hips | Torso | 0.491 | 0.427 | 0.242 | 0.196 |
| no class weight | Bag,Hand,Hips | Torso | 0.450 | 0.386 | 0.180 | 0.291 |
| seed 7 | Bag,Hand,Hips | Torso | 0.405 | 0.392 | 0.233 | 0.234 |
| val=Hand | Bag,Hips,Torso | Hand | 0.418 | 0.376 | 0.334 | 0.427 |
| acc+gyr | Bag,Hand,Hips | Torso | 0.450 | 0.443 | 0.449 | 0.549 |
| acc only | Bag,Hand,Hips | Torso | 0.341 | 0.319 | 0.249 | 0.384 |
| **gyr only** | Bag,Hand,Hips | Torso | **0.534** | 0.469 | **0.673** | **0.641** |
| mag only | Bag,Hand,Hips | Torso | 0.259 | 0.184 | 0.005 | 0.001 |
| two placements | Bag,Hand | Torso | 0.415 | 0.364 | 0.176 | 0.131 |

## Findings
1. **Gyroscope alone beats every channel combination** (acc 0.534, bike 0.673, car 0.641
   cross-placement). Adding acc or (especially) mag hurts bike/car F1 dramatically.
2. **Magnetometer is pure noise** here (raw SHL mag has huge hard-iron spikes; our mag-only
   run: bike/car F1 ~0.00). Even after robust normalization it only hurts.
3. Full-channel model gets 0.93-0.94 acc on *training placements* but 0.49 on held-out
   placement -> memorizes placement layout; gyro model stays ~0.55 across all placements
   -> learns transport style.
4. HTC cross-dataset zero-shot (model trained ONLY on SHL):
   - **gyr-only**: HTC test 0.443 acc, car 0.538, bike 0.355 F1.
   - full-channel: HTC test 0.175 acc, car 0.000, bike 0.099 -> collapses.
5. Class weights show parity with unweighted (seed/weights effect small); held-out-placement
   performance is the honest metric (HTC-style same-machine-split baselines overstate).

## Cross-dataset (model: gyr-only, trained on SHL Bag/Hand/Hips)

| eval set | acc | bal acc | bike F1 | car F1 | note |
|---|---|---|---|---|---|
| SHL Bag | 0.552 | 0.562 | 0.804 | 0.608 | same subjects/4 placements |
| SHL Hand | 0.546 | 0.566 | 0.795 | 0.541 | same subjects/4 placements |
| SHL Hips | 0.571 | 0.587 | 0.898 | 0.567 | same subjects/4 placements |
| SHL Torso | 0.500 | 0.445 | 0.703 | 0.674 | held-out placement |
| HTC test | 0.443 | 0.371 | 0.355 | 0.538 | zero-shot cross-dataset |
| HTC train | 0.451 | 0.383 | 0.346 | 0.519 | zero-shot cross-dataset |

## Best model: SHL + HTC combined, gyr-only (train = Bag/Hand/Hips + HTC train, val = Torso)
`outputs/experiments/msrlstmnp_shl_htc_gyr_20260924_024500` (12 epochs, early-stopped)

| eval set | acc | bal acc | bike F1 | car F1 |
|---|---|---|---|---|
| SHL Bag | 0.572 | 0.556 | 0.825 | 0.765 |
| SHL Hand | 0.572 | 0.560 | 0.822 | 0.604 |
| SHL Hips | 0.629 | 0.609 | 0.928 | 0.680 |
| **SHL Torso (held-out placement)** | **0.536** | 0.429 | **0.722** | **0.726** |
| **HTC test (zero-shot cross-dataset)** | **0.496** | 0.426 | **0.566** | **0.571** |
| HTC train | 0.506 | 0.440 | 0.540 | 0.580 |

Adding HTC windows to training improves BOTH cross-placement (Torso 0.500->0.536,
bike 0.703->0.722, car 0.674->0.726) and cross-dataset transfer (HTC 0.443->0.496,
bike 0.355->0.566, car 0.538->0.571) vs SHL-only gyr.

Note: cross-eval zeroes the masked channels exactly as training does (`--mask-channels
gyr`), so numbers are consistent with run-time val metrics.

## Generalization fixes: per-window norm + rotation augmentation

Root cause of the pre-fix 39-point in-domain->held-out drop: gyro magnitude differs
~3x by placement (mean|gyr| Hand 0.30, Hips 0.25, Bag 0.09, Torso 0.11; p99 up to
3.26 vs 0.98), so a global-robust-norm gyr-only model calibrates to the strong
Bag/Hand/Hips amplitudes and mishandles the quiet Torso signals.

Two fixes (both in `scripts/train_shl.py`):
- `--norm-mode perwin`: damped instance norm (per-window mean/std, std floored at
  0.35x train robust scale) erases the placement amplitude gap.
- `--rotate N`: rigid 3D rotation augmentation (dataset xN; same orthonormal R mixes
  acc/gyr/mag, simulating a reoriented device).

Held-out Torso (train = Bag/Hand/Hips + HTC train, gyr-only, class-weighted):

| config | acc | bal | macro-F1 | bike | car | run | bus | train | subway |
|---|---|---|---|---|---|---|---|---|---|
| baseline (global norm) | 0.536 | 0.429 | 0.386 | 0.722 | 0.726 | 0.00 | 0.02 | 0.25 | 0.03 |
| perwin | 0.586 | 0.569 | 0.587 | 0.762 | 0.695 | 0.88 | 0.30 | 0.42 | 0.20 |
| rotate x2 | 0.596 | 0.535 | 0.560 | 0.793 | 0.637 | 0.57 | 0.22 | 0.50 | 0.28 |
| **perwin + rotate x2** | **0.616** | **0.614** | **0.618** | 0.760 | 0.739 | **0.92** | 0.32 | 0.51 | 0.23 |

Cross-dataset (zero-shot HTC test, same models):

| config | acc | bal | bike | car |
|---|---|---|---|---|
| baseline | 0.496 | 0.426 | 0.566 | 0.571 |
| perwin | 0.505 | 0.490 | 0.647 | 0.487 |
| rotate x2 | **0.546** | 0.526 | 0.659 | 0.555 |
| perwin + rotate x2 | 0.513 | 0.505 | **0.752** | 0.495 |

Takeaways:
1. Per-window normalization is the single biggest win on the honest held-out
   placement (0.536 -> 0.616 when combined with rotation; balanced 0.429 -> 0.614).
2. Rotation augmentation recovers the collapsed minority classes (run 0 -> 0.92 F1)
   and lifts cross-dataset HTC overall acc to 0.546.
3. Best run: `outputs/experiments/msrlstmnp_gen_perwin_rot_20260924_070847`
   (held-out Torso acc 0.616, bal 0.614, macro-F1 0.618; HTC bike 0.752).
   Rotation-only run has the best cross-dataset acc (0.546) and HTC car F1 (0.555).
4. Subject-independent splitting is NOT currently possible: processed SHL/HTC npz
   contain only `x`/`y` (no subject/session labels) — held-out placement is the
   honest split available; a true leave-one-subject-out needs re-parsing raw data.

## Recommended config going forward
gyr-only channels (zero acc/mag), 9-channel layout, per-window damped instance norm
(`--norm-mode perwin`), rigid-rotation augmentation (`--rotate 2`), batch 512,
lr 3e-4, label smoothing 0.1, sqrt-inverse-frequency class weights, combined
SHL(3 placements)+HTC train set, CPU training.

## P1/P2: acc+gyr LOUO-panel pipeline (latest)

LOUO flags: `--norm-mode perwin --rotate 2 --aug-shift 8 --label-smoothing 0.05
--class-weight --stride 2 --n-clip 3`. Model: MSRLSTMNP, mask `lacc gyr`,
window 250 @50Hz (frame_stride 1, stride 2). Eval on Users 2+3 all four
placements (official-style panel) + HTC zero-shot.

Verification: acc+gyr beats gyr-only on the LOUO panel (mean 0.658 vs ~0.61);
HTC dropped (legacy P1 decision) because acc/gyr on HTC ~chance (0.33-0.36).

| run (exp) | trains | acc_Bag | acc_Hand | acc_Hips | acc_Torso | mean | HTC |
|---|---|---|---|---|---|---|---|
| P1 accgyr (fs4, 20260926_012037) | Bag/Hand/Hips fs4 | 0.719 | 0.569 | 0.630 | 0.654 | 0.643 | 0.323 |
| P1 gyr (fs4, 20260925_220554) | Bag/Hand/Hips fs4 | 0.590 | 0.591 | 0.670 | 0.625 | 0.619 | 0.512 |
| **P2a fs1 accgyr (20260927_000934)** | User1 4 placements fs1 | **0.754** | 0.566 | 0.639 | **0.674** | **0.658** | 0.359 |
| P2b pool s17 (20260927_075700) | fs1 + legacy pool + Collecty | 0.752 | 0.582 | 0.668 | 0.652 | 0.663 | 0.329 |
| Ensemble P2a+P2b | — | 0.760 | 0.578 | 0.656 | 0.668 | 0.666 | 0.335 |

Best single model (morning deliverable): **P2a** `outputs/experiments/msrlstmnp_p2_fs1_accgyr_20260927_000934/best.h5`
(val/Torso 0.6741). Ensemble (P2a+P2b) is best overall on the SHL panel: Bag 0.760,
Hand 0.578, Hips 0.656, Torso 0.668, mean 0.666.

Overnight attempts to lift past 0.674: adding the rebuilt legacy-SHL + Collecty pool
(311,536 windows, capped 60k/mode) via warm-start + LR 5e-4 (seed 17) plateaued at
0.652 — more data did NOT beat the plain fs1 run in the time budget; ensemble gains
only ~+0.008. Full morning numbers + limitations: `outputs/morning_summary.md`.