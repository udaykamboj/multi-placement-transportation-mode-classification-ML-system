# Data Formats & Parsing

## Standardized npz schema
All training npz: `x` float32 `(N, T, 9)` = [accX accY accZ | gyrX gyrY gyrZ | magX magY magZ],
`y` int `(N,)` ∈ {0..7} = [still, walk, run, bike, car, bus, train, subway].
SHL windows: 5 s @100 Hz → 250 samples @50 Hz (stride 2). HTC windows: 450.
`--mask-channels gyr` zeros acc/mag AFTER normalization (constant channels → input
channel removal, layout preserved).

## SHL-2026 (already parsed; zips deleted)
- `src/data/parse_shl2026.py` → train placements npz; `parse_shl2026_user1.py` → User1,
  196,072 windows/placement, frame-stride aware. Validation npz have NO GPS channel.

## SHL legacy — Complete User1–Hips v2 (zip now single 20 GB file)
`zipfile` verified: **1986 entries**, layout `release/User1/<MMDDYY>/`:
- `Label.txt` — per-day labels (100 Hz, **row-aligned to `Hips_Motion.txt`** — same
  row counts + timestamps per day). Format: `t tok1 tok2 f3 f4 f5 f6 f7`.
  **`tok1` = 8-class mode** (0=unannotated, 1=Still, 2=Walk, 3=Run, 4=Bike, 5=Car,
  6=Bus, 7=Train, 8=Subway) — decoded + cross-validated against `labels_track_main.txt`
  (18-combo master annotation; primary mode == Label tok1) on 32 segments & both days.
  SHL-2020 challenge poster confirms this coding + protocol (train U1 all placements,
  eval U2/3 Hips) = our LOUO setup.
- `labels_track_{main,food,road,social}.txt` — master annotation: `start_ms end_ms mode18`.
- `Hips_Motion.txt` — per-day unified motion, **23 cols**: `t` then acc(1-3),
  gyr(4-6), mag(7-9, garbage/hard-iron like SHL-2026), grav/lacc(10-12), rest unused;
  90–91 files (one/day). 100 Hz, ~20 s NaN prologue per day start.
- `Hips_GPS.txt` — per-day GPS (91 files). `GPS.kml` per day.
- `Hips_Ambient/API/Battery/Cells/DeprCells/Location/WiFi.txt` — other sensors.
- `labels_track_{food,main,road,social,traffic,tunnels}.txt` — track annotations.

Parser (`scripts/parse_shl_legacy_user1.py` — done, validated 2026-09-25):
- For each day: bulk-parse `Label.txt` + `Hips_Motion.txt`, emit raw **`(N, 500, 9)`
  windows** (matches SHL-2026 schema; loader applies `--stride` → 250 at train time),
  `y` **0-based** 0..7 (still..subway), only from runs of ≥500 consecutive rows of a
  single non-zero target mode (default modes 4–8; `--modes`, `--min-hours-mode`,
  `--cap-per-mode`). GPS per-day track not produced here — the GPS-branch parser is
  separate (GeoLife + `Hips_GPS.txt` decode, see §GeoLife).
- Legacy inventory (90 Label files ≈ 360 h labeled): Still 57 h / Walk 52 / Run 18 /
  Bike 48 / Car 68 / Bus 51 / Train 56 / Subway 40 (+223 h unannotated `0`).

## SHL Preview Part 1 (User1)
Multi-placement (bag/hand/hips/torso/neck) + GPS, 3 days. Same Label/Motion layout as
above per placement; parse with the same routine (validate first — Preview used the
2019 naming `{Bag,Hand,Hips,Torso,Neck}/...`).

## Collecty (24 GB extracted, 455 trip files `17_1.txt` = `<user>_<trip>.txt`)
18-col CSV, header:
`sampleTime,accX,accY,accZ,lChangeTimeacc,gyroX,gyroY,gyroZ,lChangeTimegyro,gravX,gravY,gravZ,lChangeTimegrav,magnX,magnY,magnZ,lChangeTimemagn,label`
- 100 Hz (10 ms sample step); `sampleTime` = per-row UTC timestamp → align acc/gyr/
  grav/mag by time (each has its own `lChangeTime*` change stamp).
- `label` = string: **Car, Bus, Train, Walk, Run, Bike, Tram, E-scooter**.
- Parse plan: map label → our class indices where possible (bike→2-run→wait; SHL uses
  8 classes — Bike→bike; Tram→subway-ish or bus; E-scooter→bike; Train→train; Bus→bus;
  Car→car; Walk/Run→walk/run). Output `(N, 500, 9)` (same schema as SHL; loader strides)
  + keep grav for device-orientation algorithms. Decide: strict SHL-8 mapping vs a
  12-class model for a separate eval.

## GPS branch parser (GeoLife + SHL legacy `Hips_GPS.txt`; separate from the IMU pool)
- `Hips_GPS.txt` per-day 4-col rows `t x y z`; x/y units unverified (scaled/offset
  pseudo-coordinates, not ECEF/U TM) — decode via `GPS.kml` / multiple consecutive fixes
  before trusting; 1 Hz. This is the User1–Hips source for the GPS-fusion split.

## GeoLife (313 MB zip)
- `Data/<user>/labels.txt` TSV: `Start Time\tEnd Time\tTransportation Mode`
  (69 of 182 users labeled; modes incl. taxi/**motorcycle**/subway/bus).
- `Data/<user>/Trajectory/<yyyymmddhhmmss>.plt`: 6 header lines then
  `lat,lon,0,alt,<date-frac>,<date>,<time>`.
- Parse plan → GPS-branch benchmark npz: 1 Hz features (speed, Δheading, Δdist, ratio
  of valid fixes, dist-from-Baidu-ish semantics for subway `satellite=0` rows).

## TMD / driverBehaviorDataset
- TMD: windowed phone IMU, 5 modes — candidate for IMU-pool augmentation.
- driverBehavior: `data/` raw CSVs (acc/gyr/mag/lacc) + `groundTruth` event table —
  69 windshield-mounted events (aggressive brake/accel/turn/lane-change plus
  non-aggressive), feeds the event branch (see `10_behavior_branch.md`).