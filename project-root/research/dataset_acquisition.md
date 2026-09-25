# Acquiring motorcycle-class data (optional, for the core goal)

None of the automotive sources used so far (HTC sample, SHL-2026) contain a
**motorcycle** class. To train `motorcycle vs bicycle vs car` directly, add one
of the sources below. All three need either a free registration/login or a
reachable server; nothing here blocks the current SHL pipeline.

Drop any obtained files under `datasets/raw/<dataset-name>/` and tell the
assistant the layout — the parse/scaffold step then maps them into the standard
`(N, T, 9)` npz schema (lacc/gyr/mag) with class index `8 = motorcycle`.

## Options (best first)

### 1. NOR-TMD (Norwegian team activity/data, Idi NTNU)
- Home: `https://ilab.nrt.no/data` (free registration/access form)
- Windowed smartphone accelerometer/gyroscope, 6 classes incl. **motorcycle**,
  **bicycle**, **car**, with participant IDs -> proper person-independent splits.
- Docs: B. Bloebaum & M. E.'s transportation-mode detection papers (2016-2021).

### 2. IEEE DataPort "Smartphone IMU and GPS Dataset" (2025, DOI 10.21227/tqps-3k28)
- `https://ieee-dataport.org/documents/smartphone-imu-and-gps-dataset` (login)
- ~155 MB. Folders per mode: walking, cycling, **two-wheeler**, auto-rickshaw,
  bus, car. Each recording: `Accel.csv, Gyro.csv, Mag.csv, gps_data.csv`.
- Layout: `Smartphone 1/<mode>/<recording>/`.

### 3. "Real Track Experiment Dataset for Motorcycle Rider Behavior" (open, CC BY-NC-ND)
- `https://entrepot.recherche.data.gouv.fr/dataset.xhtml?persistentId=doi:10.57745/33XGMP`
- Mirrors: `https://solenoide.satie.ens-paris-saclay.fr/index.php/s/5mcDDFkmmbNrpa5`
  (server timed out on 2026-09-23; try both).
- Instrumented Honda CBF1000 on a racetrack: Xsens IMU 100 Hz (acc/gyr/mag,
  yaw/pitch/roll), RTK GPS 25 Hz, wheel encoders, strain gauges, `data.mat`.
- **Not smartphone-based** -> best for validating the behavior branch
  (bend-taking, roll, sharp cornering ground truth), not the classifier.

## What "ingested" means here
Convert to `(N, T, 9)` float32 [+ gyro, + mag] windows windows + integer labels,
z-score with training-only stats, then reuse `scripts/train_shl.py` /
`scripts/ablate_shl.py` with the extra class appended to `CLASS_NAMES` and
`fc_args[-1] == 9`.

---

# Enrichment sources: rare modes (bus/subway), multi-person, GPS (2026-09-24)

Goal supporting the "push toward 80%" plan: (a) put more bus/subway/train samples
in TRAINING (these rare classes drag balanced accuracy down on the LOUO eval), and
(b) an optional GPS/absolute-position ingredient. **All additions must not touch
Users 2+3** — they are the locked LOUO validation for SHL-2026.

## Leak-safety rule
Our SHL-2026 validation = Users 2+3 (mixed). The SHL 2018-2025 corpus is the SAME
3-person project (Users 1/2/3). Any release containing User 2 or User 3 data MUST
be kept out of training. Releases that are User-1-only are safe to add to the
training pool (User 1 is already the train subject). GPS-only public sets with no
IMU are safe as a separate GPS branch (not fused into the IMU eval because the
2026 validation files have NO GPS channel — documented below).

## Safe training additions (User-1-only)
1. **SHL Dataset "Complete User 1 – Hips"** (`http://www.shl-dataset.org/download/`,
   the 2018-challenge release): 391 h / ~7 months of User 1, Hips placement only,
   ALL sensors incl. GPS/WiFi/baro, 8-class labels with heavy bus/subway/train.
   Multi-part zip `.001`..`.005` (7z). Adds ~281k 5-s windows at Hips -> directly
   targets the rare classes; also gives us GPS+IMU simultaneous with labels for a
   future GPS-fusion experiment. Expected impact: bus/subway/train F1 on U2+3.
2. **SHL Preview – Part 1 only** (User 1; 3 days, all 4 placements, ~59 h): extra
   User-1 days across placements, all sensors, GPS. Small but placement-diverse.

**Forbidden (leak into U2+3 validation):** SHL Preview Parts 2/3; any SHL 2019/2020/
2021/2022/2025 train/val/test folds that include User 2 or 3; SHL-2026-Validation
(full stop — already used only as eval). SHL-2026-Test is unlabeled (no accuracy
signal; can only use for a FINAL fit on the whole thing, which we can't verify).

## GPS / absolute-position branch (separate benchmark, needs its own eval split)
- The SHL-2026 validation npz contains Acc/Gyr/Mag ONLY (no GPS/radio channels), so
  GPS fusion CANNOT be scored on the current LOUO eval. A GPS branch would require
  evaluating on a GPS-capable split of the original SHL corpus (e.g., User1-Hips
  hold-out days) — a new evaluation, apples-to-apples within that split.
- **GeoLife** (Microsoft, 182 users, GPS-only, 11 modes incl. subway/bus/**motorcycle**):
  download-on-request; Beijing. Good absolute-position + speed traces; cross-city
  transfer limited, relative features (speed/jerk/heading) may help.
- **Japan open GPS travel-mode set** (arXiv 2109.08527, 7 volunteers, 1 month:
  walk/bike/bus/rail, 1 Hz records) — open via arXiv page.
- **Swiss GC benchmark** (`github.com/mie-lab/mode_detect`): ~365k labeled GNSS
  stages (bus/train/tram/car/walk/bike/e-bike), OSM features, open framework.
- Literature anchor: SHL Challenge 2021 (GPS+radio only) — radio/GPS mode was
  substantially easier; the 2021 winner reached high F1 from GPS/radio. This is the
  honest route to "~80%": it changes the sensor modality & the eval, not the data.

## Planned ingestion at "the end" (after R3 + ensemble complete)
1. Free disk (delete superseded experiment dirs, keep metrics/best.h5 of winners).
2. Download SHL User1-Hips complete + Preview Part1; parse to `(N, 250/500, 9)`
   by resampling 100 Hz + extracting lacc/gyr (and, for the GPS branch, lat/lon/
   speed per window).
3. Extend `CLASS_NAMES`-agnostic loader to over-sample bus/subway/train in the mix
   (they are what balanced accuracy needs most).
4. Re-train best LOUO config with the enlarged safe training pool; re-eval on the
   same locked U2+3 panel + HTC_test; compare.
5. Optional GPS-branch: train/eval on a GDP-capable User1 holdout split and report
   separately (documented as a different benchmark than the IMU LOUO).
## Acquisition status (verified live, Sep 25 2026)
| Dataset | Status | Location | Contents |
|---|---|---|---|
| SHL User1-Hips v2 (.001-.005) | DOWNLOADED (19.98 GB, verified) | datasets/raw/shl_legacy/ | 7mo User1 hips, all 8 modes + GPS/WiFi/Pressure/Light/IMU |
| SHL Preview Part1 (User1) | DOWNLOADED (2.90 GB, verified) | datasets/raw/shl_legacy/ | Multi-placement (bag/hand/hips/torso/neck) + GPS |
| GeoLife 1.3 (MS official) | DOWNLOADED (313 MB) | datasets/raw/geolife/GeolifeTrajectories1.3.zip | All 182 users, `Data/<u>/labels.txt` start/end/mode for 69 u; .plt lat/lon/alt/time |
| TMD (Transportation-Mode-Detection) | DOWNLOADED (51 MB) | datasets/raw/tmd/ | Phone IMU, 5 modes: car/bus/train/stand/walk; any sensors |
| Swiss GC (mie-lab/mode_detect) | DROPPED | - | code only; data in private PostGIS DB |
| Japan GPS (AV-GPS-Dataset, arXiv 2109.08527) | DROPPED | - | repo removed/renamed; GeoLife covers GPS branch |
| PPC GNSS+IMU (Nagoya/Tokyo) | DROPPED | - | OneDrive requires browser auth w/ curl; car-only anyway |

## GeoLife parse layout
- labels: `Data/<user>/labels.txt` TSV: `Start Time\tEnd Time\tTransportation Mode` (e.g., bus, train)
- trajectories: `Data/<user>/Trajectory/<yyyymmddhhmmss>.plt` rows: `lat,lon,0,alt,<date-frac>,<date>,<time>` (GM~ UCT), header 6 lines
- NOTE: GeoLife mode set includes walk/bike/bus/car/train/subway/taxi/motorcycle/airplane/boat/run (only 69 of 182 users labeled)

## Round-2 acquisitions (Sep 25 2026)
| Dataset | Status | Notes |
|---|---|---|
| driverBehaviorDataset (jair-jr/umi) | DOWNLOADED (71 MB, data/ with accel+gyro+mag+linacc CSVs + groundTruth events) | 69 windshield-mounted driving events (aggressive brake/accel/turns/lane-change + non-agg) - harsh-driving event task |
| Collecty (Zagreb, 15 users, 8 modes incl Bike/Tram/E-scooter) | GATED -> manual Kaggle (10.34740/kaggle/dsv/4976711) | 242 h @100Hz IMU (linacc+gyro+gravity+mag), strongest bike/tram gap-filler; needs `kaggle datasets download` with account |
| TAU Urban Acoustic Scenes 2022 | SKIPPED | audio modality, not scoreable vs IMU eval |
| dt-cargo trucks (TUM) | SKIPPED | GPS-only speed, trucks, weak fit |
| NetMob 2025 trips | SKIPPED | CDR-based, not window-level IMU |
| MobiAct/HuGaDB/MotionSense/UCI-HAR | SKIPPED | no transport modes |
| IEEE Jodhpur IMU+GPS (tqps-3k28) | GATED | IEEE DataPort subscription (has two-wheeler/moto) |

## SHL official download page verdict
Only two releases exist beyond Challenge zips: SHL Preview (3 parts) + SHL Complete User1-Hips (v2). All safe U1-only SHL = Preview Part1 + User1Hips (both held). No separate yearly U1-only dumps. Preview Parts 2/3, any 2018-2025 challenge data = U2/U3 LEAK = forbidden.

## Manual-download candidates for user (need Kaggle account)
- Collecty: `kaggle datasets download -d ...` (10.34740/kaggle/dsv/4976711) -> bike+tram+e-scooter IMU
