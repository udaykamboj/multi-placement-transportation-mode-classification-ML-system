# Data Inventory

All paths relative to `project-root/datasets/` (→ `/Volumes/Extreme SSD/sigma_data/datasets`).

## Collected (on disk, verified)
| Dataset | Path | Size | Class set | Rate | Notes |
|---|---|---|---|---|---|
| SHL-2026 Train (User1) | `processed/shl2026/train_{Bag,Hand,Hips,Torso}.npz` | 3.3 GB × 4 | SHL 8 | 100 Hz→50 Hz | ~196k windows × 500 × 9 per placement; source zips deleted |
| SHL-2026 Validation (U2+3) | `processed/shl2026/{Bag,Hand,Hips,Torso}.npz` | 495 MB × 4 | SHL 8 | 100 Hz→50 Hz | **locked eval**, 28,789 frames/window-set; Acc/Gyr/Mag only |
| HTC driving sample | `processed/htc/` | small | SHL 8 | 12-ch | 10 000 × 450 win, 7000/1500/1500 split; no motorcycle |
| SHL Complete User1–Hips v2 | `raw/shl_legacy/` | 20.0 GB zip + parts | SHL 8 | 100 Hz | 7 months, Hips, ALL sensors incl GPS/WiFi; multi-part zip now concatenated |
| SHL Preview Part 1 (User1) | `raw/shl_legacy/` | 2.90 GB (inside shl_legacy) | SHL 8 | 100 Hz | 3 days, 4+ placements, GPS; parts 2/3 = FORBIDDEN leak |
| GeoLife 1.3 (MS) | `raw/geolife/GeolifeTrajectories1.3.zip` | 313 MB | 11 modes | 1–5 s GPS | 182 users, 69 labeled; walk/bike/bus/car/train/subway/taxi/**motorcycle**/... |
| Collecty (Zagreb) | `raw/collecty/Collecty data/archive/*.txt` | **24 GB** extracted | Car, Bus, Train, Walk, Run, Bike, Tram, E-scooter | 100 Hz | 15 users / 455 trips; 18-col CSV acc+gyr+grav+mag; zip was 5.9 GB |
| TMD (deveshsangwan) | `raw/tmd/` | 51 MB | car/bus/train/stand/walk | phone IMU | Transportation-Mode-Detection repo |
| driverBehaviorDataset (jair-jr) | `raw/driver_behavior/` | 160 MB (incl .git junk) | 69 events | — | `data/` raw acc/gyr/mag/lacc CSVs + groundTruth event labels |

**SSD totals:** ~42 GB data + ~10 GB processed; ~1.5 TB free. System disk ~29 GB free.

## Gated (blocked on registration/login)
- **NOR-TMD** — ilab.nrt.no/data (registration); 6 classes incl motorcycle.
- **IEEE DataPort "Smartphone IMU and GPS"** — 10.21227/tqps-3k28 (~155 MB;
  two-wheeler/moto; requires IEEE subscription).
- **Real Track Motorcycle** (Honda CBF1000, Xsens+RTK) — 10.57745/33XGMP (registration).

## Dropped / skipped (verified dead or wrong scope)
| Set | Reason |
|---|---|
| Japan AV-GPS (arXiv 2109.08527) | repo removed; GeoLife covers the GPS branch |
| Swiss GC (mie-lab/mode_detect) | code only; data in private PostGIS DB |
| PPC GNSS+IMU | OneDrive blocks curl; car-only anyway |
| TAU audio scenes 2022 | audio modality, not scoreable vs IMU eval |
| dt-cargo trucks (TUM) | GPS-only speed, trucks, weak fit |
| NetMob 2025 trips | CDR-based, not window-level IMU |
| MobiAct / HuGaDB / MotionSense / UCI-HAR | no transport modes |

## Forbidden for training (leak to U2+3 eval)
SHL Preview **Parts 2/3**; any SHL 2018–2025 challenge fold containing User 2/3;
SHL-2026-Validation itself; SHL-2026-Test (unlabeled, only usable as final unverifiable fit).