# Model & Architecture

## Model
**MSRLSTMNP** (Shah et al.), vendored from `github.com/maxwang967/MSRLSTM-open` into
`project-root/external/msrlstm/` (plain files; embedded `.git` removed so the outer
repo stays self-contained).

Pipeline: 1D-CNN encoder → BiLSTM → multi-head attention → FC head → softmax (8 classes).
Default hyperparams from the paper's `msrlstm_shl.yaml`: `cnn [32,3]`, `lstm [128,36,128]`,
`attention [128,128]`, `fc [128,256,512,1024,8]`, dropout 0.2, BN on.

## The three coupling constraints (each caused a real crash)
MSRLSTMNP is tightly dimension-coupled; every change below was found the hard way:
1. **`attention[1] == lstm[0]`** — attention branch does `multiply([lstm, dense])`;
   mismatched dims → shape error. Scaled config uses `attention [128,160]` paired with
   `lstm [160,...]`.
2. **`resnet.filters[1] == resnet.filters[3]`** — the shortcut conv (F4) ADDS its output
   to the F2 output in the "bottleneck" block; `filters[1] != filters[3]` → `(63,128)`
   vs `(63,160)` add error. Final: `filters [128,192,160,192]`.
3. (implied) `fc[-1] == n_classes`, conv channel continuity across `resnet` stages.

## Configs (tracked)
| Config | cnn | lstm | attention | resnet filters | windows | params |
|---|---|---|---|---|---|---|
| `msrlstm_small.yaml` (base) | [32,3] | [128,36,128] | [128,128] | [64,128,128,128] | 250/450 | ~884 k |
| `msrlstm_shl.yaml` | [32,3] | [128,36,128] | [128,128] | [64,128,128,128] | 250 | same base |
| `msrlstm_shl_louo_scale.yaml` (R3) | **[48,3]** | **[160,36,160]** | **[128,160]** | **[128,192,160,192]** | 250 | **1,883,896** (verified standalone build) |

R3 scaled config: `epochs 30`, batch 512, lr 3e-4, early-stop patience 8. Caveat: R2
peaked at epoch 36 — 30 epochs may undercut the peak; extension candidate.

## Channel findings (why gyr-only wins)
- **Gyroscope alone beats every combination** (held-out-placement Torso acc 0.534,
  bike 0.673, car 0.641 F1; full-channel 0.491; acc-only 0.341; mag-only 0.259 ≈ noise).
- SHL mag has huge hard-iron spikes; even robust-normalized it only hurts.
- Full-channel memorizes placement layout (0.93 train-placement acc → 0.49 held-out);
  gyro learns transport *style* (~0.55 across all placements).
- Cross-dataset zero-shot proof: gyr-only HTC 0.443 car 0.538; full-channel 0.175 car
  0.000 → collapse.

## Why scaling helps (R3)
Fixed CNN/LSTM fed by per-window-normalized gyr still carries big per-window variance;
larger capacity + the balanced fc head was the hypothesis behind the scaled config.
LOUO train pool = SHL-2026 User1 (4 placements) + HTC, gyr-only, ~1.88 M params.