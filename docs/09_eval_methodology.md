# Eval Methodology

## Panels (everything is reported against these)
| Panel | Content | Purpose |
|---|---|---|
| SHL-2026 validation | U2+3, 4 placements × 28 789 frames (Acc/Gyr/Mag, 50 Hz, 9-ch) | **Prime LOUO score** |
| held-out placement | Torso (train = Bag/Hand/Hips) | generalization ablation (pre-LOUO era) |
| HTC test / train | 1500 / 1500 window split | cross-dataset transfer sanity |
| LOUO panel | User1 → U2+3 (both same-corpus but disjoint subjects) | the real competition setting |

## Metrics
Accuracy (overall), balanced accuracy, macro-F1, per-class precision/recall/F1,
confusion matrix — all from `metrics.json` per run. `eval_cross.py` writes `cross_dataset.json`. `ensemble_eval.py` averages softmax over seeds then re-scores the panels.

## Leak rule (must never break)
Any SHL release containing **User 2 or 3** is forbidden in training. Verified forbidden:
SHL Preview Parts 2/3, all 2018–2025 challenge folds (they reuse the same 3-subject
project), SHL-2026-Validation, and SHL-2026-Test for score tuning (unlabeled; final-fit
only, unverifiable). Safe additions: SHL User1–Hips (7 months), Preview Part 1.

## GPS branch (separate benchmark, don't mix)
Validation npz has **no GPS channel** → GPS fusion can't score on the LOUO panel. To
value a GPS/WiFi branch we must build a *GPS-capable* split from User1–Hips /
Preview Part 1 / GeoLife and report it as a **different benchmark** (apples-to-apples
within that split). SHL-2021 (GPS+radio only) was far easier — its winners' F1 is the
anchor for "~80%+ is real with radio/GPS".

## Planned additions to the eval stack
- **Test-time adaptation**: the validation features are fair game (unlabeled). Plan:
  BN-statistics adaptation + consistency-based self-training over U2+3 before scoring
  (needs TF-graph care — no standalone Keras-3 scripts). Expected +2–4 points.
- **Ensemble eval**: mean-softmax over R2 seed 7 + chaser seeds 99/123 (pending).
- A/B probes (locked panel): SHL-only vs merged(+Collecty/TMD); ±domain-randomization;
  ±TTA — decide the final all-data config *before* the one final training run.