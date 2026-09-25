# Acquisition Log

Chronological record of what was chased, fetched, dropped, or blocked.

## Round 1 (2026-09-23 → 2026-09-24) — motorcycle-class sources + enrichment
| Set | Action | Verdict |
|---|---|---|
| HTC sample | had already | in pipeline since start (no motorcycle class) |
| NOR-TMD | tried | **BLOCKED** — ilab.nrt.no registration |
| IEEE Jodhpur IMU+GPS (tqps-3k28) | tried | **BLOCKED** — IEEE DataPort subscription |
| Xsens motorcycle (10.57745/33XGMP) | tried | **BLOCKED** — registration; secondary mirror timed out |
| SHL User1–Hips v2 + Preview Part1 | downloaded | **DONE** (both safe: User-1-only) |
| GeoLife 1.3 | downloaded | **DONE** — official MS link `https://download.microsoft.com/download/f/4/8/f4894aa5-fdbc-481e-9285-d5f8c4c4f039/Geolife%20Trajectories%201.3.zip` |
| Swiss GC / Japan AV-GPS / PPC | investigated | **DROPPED** — dead/remote-gated |

## Round 2 (2026-09-25) — rare modes + harsh events
| Set | Action | Verdict |
|---|---|---|
| TMD (Transportation-Mode-Detection) | git clone → /tmp → copy to SSD | **DONE** 51 MB (exFAT-safe) |
| driverBehaviorDataset (jair-jr) | download | **DONE** 160 MB incl `.git` junk; `data/` holds raw sensor CSVs |
| Collecty (Zagreb, official full) | Kaggle | **DONE** — 5.9 GB zip → **24 GB extracted**; `merdelic/dataset-for-multimodal-transport-analytics`; required Kaggle token (user-provided) |
| TAU audio / trucks / NetMob / MobiAct etc. | evaluated | **SKIPPED** — wrong modality / no transport modes |

## SHL official download page verdict (verified live)
Only two non-challenge releases exist: **SHL Preview (3 parts)** and **SHL Complete
User1–Hips (v2)**. No separate yearly User-1-only dumps. Safe U1-only SHL =
Preview **Part 1** + User1–Hips (both held). Everything else on the page is a
2018–2025 challenge zip containing User 2/3 = **leak, forbidden**.

## Multi-part zip fix (2026-09-25)
`SHLDataset_User1Hips_v2.zip.001–.005` were byte-sliced chunks of one zip
(`.001` begins with `PK\x03\x04` local header). Concatenated:
`cat SHLDataset_User1Hips_v2.zip.00{1..5} > SHLDataset_User1Hips_v2.zip`
→ **20,004,343,117 B**, opened by Python `zipfile` (1986 entries). Parts kept for
now (+20 GB); roadmap: `unzip -t` full check then delete parts.

## Open acquisition items
- **Collecty volunteer-18 subset** (`phananh715/collecty-dataset-volunteer-18`, 129 MB)
  — alternate if we want a single-subject all-modes mini-set; not needed while full set held.
- Motorcycle sources remain gated (see `03_data_inventory.md`).