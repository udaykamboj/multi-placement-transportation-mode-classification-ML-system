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
- `Label.txt` — per-day labels. Line 1: `1488376622000 0 0 0 0 0 0 0` (epoch-ms then
  7 fields — exact SHL legacy one-hot semantics to confirm at parse time; `Label.txt`
  maps time → transport mode).
- `Hips_Motion.txt` — per-day unified motion (acc/gyr/mag + light/pressure columns);
  90–91 files (one/day). 100 Hz, epoch-ms timestamps.
- `Hips_GPS.txt` — per-day GPS (91 files). `GPS.kml` per day.
- `Hips_Ambient/API/Battery/Cells/DeprCells/Location/WiFi.txt` — other sensors.
- `labels_track_{food,main,road,social,traffic,tunnels}.txt` — track annotations.

Parse plan (`scripts/parse_shl_legacy_user1.py` — skeleton with `--inspect`):
1. For each day: read `Hips_Motion.txt` (skip header, keep acc/gyr columns), resample
   to constant grid if needed; slice 5 s windows matching `Label.txt` timestamps → rare
   classes over-sampled (bus/subway/train) to balance the pool; emit
   `(N, 250, 9)` npz + a **1 Hz GPS track** npz (lat/lon/speed per window) for the GPS branch.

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
  Car→car; Walk/Run→walk/run). Output `(N, 250, 9)` + keep grav for device-orientation
  algorithms. Decide: strict SHL-8 mapping vs a 12-class model for a separate eval.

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