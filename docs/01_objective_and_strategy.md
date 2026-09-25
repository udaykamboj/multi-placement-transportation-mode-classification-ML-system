# Objective & Strategy

## The plan
Master plan: `../Detect_Harsh_Driving.md` (20-phase document). Core deliverables:

1. **SHL-2026 8-class transportation-mode classifier** (still / walk / run / bike /
   car / bus / train / subway) from smartphone sensors.
2. **LOUO (leave-one-subject-out) system**: train on *User 1 only*, evaluate on
   **Users 2 + 3** (the SHL-2026 validation npz we hold). The validation subjects are
   locked and must never appear in training (leak-free).
3. **Motorcycle class** beyond SHL's 8 (optional; gated datasets currently block it).
4. **Harsh-driving / event detection** (physics-based behavior layer).

## SHL-2026 eval reality
- Validation npz = **Acc/Gyr/Mag only, 9 channels** (no GPS/WiFi/baro).
- → Any accuracy number must come from IMU. A GPS/WiFi branch **cannot be scored on
  the official eval**; it needs its own GPS-capable benchmark.

## Honest accuracy read (2026-09-25)
- IMU-only on *unseen* subjects (U2+3) is a hard generalization problem. Practical
  ceiling with ALL safe data + domain randomization + heavy ensembling ≈ **72–78%**.
- The ≥80% target is only reachable through GPS/WiFi **fusion** (own benchmark, not
  the competition metric) — SHL-2021 (GPS/radio only) was substantially easier, its
  winners scored high. This is a *definitional* fork the user must choose: optimize
  for the SHL-2026 leaderboard (IMU-only) vs optimize for a real product (GPS fusion).
- Biggest remaining IMU levers (engineering, not data):
  1. **Test-time adaptation** on the unlabeled validation features (BN-statistics
     adaptation + consistency self-training) — legal, currently unplanned. Likely +2–4.
  2. Domain-randomized pseudo-subject augmentation.
  3. Ensembling multiple seeds (mean-softmax).
- We can never obtain real U2/U3 signals; no dataset fixes that. All gains come from
  generalization engineering + safe extra U1-only data (legacy SHL) + matching rare
  modes (Collecty).

## Strategy levers (in priority order)
1. **Rare-mode boosting** — bus/subway/train drag balanced accuracy; legacy SHL
   User1 (7 months Hips) directly over-samples them. Collecty adds bike/tram/e-scooter.
2. **Domain randomization** — per-window normalization + 3D rotation augment +
   shift aug handle the cross-placement/cross-subject amplitude gap.
3. **Ensembling + test-time adaptation** on the locked eval.
4. **GPS branch** (GeoLife + SHL U1 GPS) as a separate, product-grade benchmark.
5. **Motorcycle** class when gated data (NOR-TMD / IEEE Jodhpur) becomes reachable.