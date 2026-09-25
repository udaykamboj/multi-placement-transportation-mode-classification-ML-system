# Behavior / Harsh-Driving Branch

Secondary deliverable: detect harsh riding/driving events from the phone IMU, layered
on top of (or alongside) the transport classifier. The plan's original framing was
**motorcycle vs bicycle vs car + harsh behavior**; SHL-8 became the scored core, the
event layer stays a product feature.

## `src/behavior/` (physics-based, previously built)
- `signal.py` — gravity compensation (complementary filter), spike reject,
  median/EMA smoothing.
- `events.py` — rule-based, speed-adaptive detector with severity 0..1 and trip
  aggregation: `harsh_brake / harsh_accel / sharp_corner / instability / speeding`.
  Entrance: `analyze_trip(lin_acc, gyro, speed, fs=50.0, heading_axis=2)` → `summarize(events)`.
- Reference architecture: **TeleDrive** (MIT, GitHub) — 1D-CNN + rule hybrid for
  two-wheelers (external reference, not vendored).

## Ground truth now available
`datasets/raw/driver_behavior/data/` (jair-jr):
- raw sensor CSVs per drive (acc/gyr/mag + linear acc),
- `groundTruth` events: **69** labelled windshield-mounted events —
  aggressive brake / aggressive acceleration / aggressive turn / aggressive lane change
  + non-aggressive controls.

Plan: align sensor streams to the event table with timestamps → build an event-detection
eval (segment-level tags: aggressive vs benign vs none); reuse `src/behavior/` rules as an
interpretable baseline, optionally fine-tune the SHL classifier's gyr features as a
feature extractor for a small event head.

## Scope decisions (honest constraints)
- The 69-event set is small → treat as a **products demo/eval**, not a scored primary.
- Motorcycle-specific behavior validation (bend-taking/roll) would need Xsens data —
  still gated (10.57745/33XGMP).