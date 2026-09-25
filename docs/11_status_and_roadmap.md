# Status & Roadmap (2026-09-25)

## Live processes
| Job | pid | State |
|---|---|---|
| R3 `louo_r3_scale` (seed 17), scaled config | 42252 | RUNNING, ~epoch 6/30; E3 val 0.5942; ~12–15 min/epoch → ~5–6 h total |
| seed chaser `queue_seeds.py` (waits for R3, then seeds 99 → 123 of R2 config) | 42517 | WAITING |
| Collecty download | 43597 | DONE (24 GB extracted, verified 455 files) |
| legacy zip concat | — | DONE (20,004,343,117 B, opens, 1986 entries) |

## What is READY to act on now (zero-CPU tasks)
- `scripts/parse_shl_legacy_user1.py --inspect --zip datasets/raw/shl_legacy/SHLDataset_User1Hips_v2.zip`
  → now works (single-file zip). Next: confirm `Label.txt` semantics + `Hips_Motion.txt`
  column order, then implement the full parser (rare-mode-balanced windows + 1 Hz GPS track).
- Collecty header confirmed → write `scripts/parse_collecty.py` (time-aligned
  acc/gyr/grav/mag → `(N,250,9)` + label mapping for SHL-8 reuse).
- GeoLife parser for the GPS-branch benchmark.

## Ordered next steps
1. **Write the remaining parsers** (legacy SHL conversion, Collecty, GeoLife) — CPU-light.
2. **R3 finishes** (~5–6 h) → chaser auto-runs seeds 99/123 (R2 config).
3. **Ensemble eval** the R2 family: `scripts/ensemble_eval.py --exps R2 + s99 + s123` →
   record the LOUO ensemble number in `research/shl_results.md` + docs.
4. **Rare-mode boost retrain**: best config + legacy-SHL windows (bus/subway/train
   over-sampled) → re-eval on the locked U2+3 panel. Compare to R2.
5. **Probe A/Bs (locked panel)**: SHL-only vs merged(+Collecty/TMD); ±domain-randomization;
   ±test-time adaptation. Numbers decide the single final all-data config.
6. **One final all-data training run** (3–5 seeds) → ensemble → report.
7. **GPS branch**: build GPS-capable split (User1–Hips hold-out days + GeoLife),
   train/eval separately; document as its own benchmark. This is where "≥80%" lives.
8. **Cleanup/archive**: `unzip -t` on the 20 GB legacy zip then delete the 5 parts (−20 GB);
   prune superseded experiment dirs (keep best.h5 + metrics.json of winners).
9. **Docs/maintenance**: keep `docs/` current at every checkpoint; commit + push.

## Open questions for decision
- **Define "success"**: leaderboard-optimized IMU-only (~75–78% honest) vs product-style
  GPS-fusion benchmark (~85%+)? This fork cannot be closed by data.
- Subway F1 = 0.014 (worst class): does legacy SHL (7 months U1, heavy subway) truly
  fix it, or is subway-collapses-to-train a placement/orientation artifact (Hips vs Torso)?
- Collecty label mapping (Tram/E-scooter → SHL-8) — strict mapping vs a 12-class model
  for a separate eval.
- Extend R3 beyond 30 epochs if its curve is still rising at epoch 30 (R2 peaked at 36).