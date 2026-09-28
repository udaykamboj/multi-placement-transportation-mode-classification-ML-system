# Status & Roadmap (2026-09-25)

## Live processes
| Job | pid | State |
|---|---|---|
| `p2_supervisor.py` (chain: prepare→train→eval) | 64147 | waiting on prepare output |
| `prepare_data.py` p2_fs1_accgyr (fs1 x rotate2 memmap) | 63760 | running (~25 min) |
| `parse_shl_legacy_user1.py` pool build (modes 4-8, cap 120k) | 63843 | running (nice-10) |
| P1 channel test (gyr vs acc+gyr, fs4, seed 7) | — | **DONE** — acc+gyr wins 0.643 vs 0.619 (see 08) |
| seed chaser (R2-config seeds 99/123) | — | STOPPED — superseded by P1/P2, not relaunched |
| Collecty download | — | DONE (24 GB extracted, verified 455 files) |
| legacy zip concat | — | DONE (20,004,343,117 B, opens, 1986 entries) |

**Hardware constraint discovered this session: 16 GB RAM.** Full-data fs1 x rotate2
(1.57M windows = 14 GB float32) thrashed swap at 100% (34 GB) when built in RAM.
Fix: `scripts/prepare_data.py` streams rotation/norm/clip/mask into a disk memmap
(byte-identical to `train_shl`'s in-RAM path — RNG-journal parity verified 0.0);
`train_shl --prebuilt <dir>` trains from it at ~5–7 GB RSS. Pools (legacy/Collecty)
are baked into the memmap at prepare time (`--extra-pool`), never appended live.

## What is READY to act on now (zero/light-CPU)
- `scripts/parse_shl_legacy_user1.py` — **DONE + validated** (Label tok1 = 8-class mode,
  1:1 row-aligned; Motion = 23-col; 360 h labeled across 90 days; 250517 parse matched
  per-day exact window counts). Full 90-day pool build running now.
- `scripts/parse_collecty.py` — **DONE + validated** on 17_1.txt (1359 windows, 0.5 s);
  full 455-file run queued (P2b).
- `scripts/parse_geolife.py` — **DONE + validated** on user 010 (224,892 GPS rows; speeds
  sane after Excel-serial datetime fix); full run queued (GPS branch).

## Ordered next steps
1. ~~P1 channel test~~ **done**: acc+gyr (p1_accgyr) wins LOUO; HTC dropped.
2. **Run full legacy pool build** (in flight) + full Collecty/GeoLife parses.
3. **P2 (fs1 full User1, acc+gyr, memmap)**: prepare → train (45e) → eval — chained in
   supervisor; then **P2b** seeds {17, 23, 42} with `--extra-pool` baked in.
4. **Ensemble eval** the P2 seed family (`scripts/ensemble_eval.py`) → LOUO ensemble
   number in `research/shl_results.md` + docs.
5. **TTA / norm-adapt lever** if needed to close to 80%.
6. **GPS branch**: build GPS-capable split (User1–Hips hold-out days + GeoLife), decode
   `Hips_GPS.txt`, train/eval separately; document as its own benchmark.
7. **Cleanup/archive**: `unzip -t` on the 20 GB legacy zip then delete the 5 parts (−20 GB);
   prune superseded experiment dirs (keep best.h5 + metrics.json of winners).
8. **Docs/maintenance**: keep `docs/` current at every checkpoint; commit + push.

## Open questions for decision
- Subway F1 with acc+gyr improved 0.02→0.38 vs gyr-only (Bag); does the legacy pool
  (40 h User1 subway) close the rest?
- Collecty label mapping (Tram/E-scooter → SHL-8) — strict mapping vs a 12-class model
  for a separate eval.