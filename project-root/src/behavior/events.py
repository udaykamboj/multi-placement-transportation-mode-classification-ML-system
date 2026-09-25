"""Rule-based harsh-driving / harsh-riding event detector.

Implements the physics-based scheme from the project plan:

    GPS            -> speed, speed change
    accelerometer  -> longitudinal / lateral acceleration
    gyroscope      -> angular velocity (yaw rate, roll rate)

Signals come from the transport-mode classification stage; thresholds are
speed-adaptive so a scooter at 20 km/h is not judged like a car at 100 km/h.

Reference:
  - TeleDrive (sharansergio-creator) speed-adaptive rule engine
  - Torque/Risk et al. rule-based harsh maneuvering detection
"""

import dataclasses
from typing import Dict, List, Optional

import numpy as np


@dataclasses.dataclass
class DrivingEvent:
    kind: str  # harsh_brake | harsh_accel | sharp_corner | instability | speeding
    start: float  # seconds
    end: float  # seconds
    severity: float  # 0..1
    detail: str = ""


@dataclasses.dataclass
class EventConfig:
    # acceleration thresholds in fraction of g (9.81 m/s^2), speed-adaptive
    brake_lo_g: float = 0.25   # |longitudinal accel| above this => maybe harsh
    brake_hi_g: float = 0.45
    accel_lo_g: float = 0.30
    accel_hi_g: float = 0.50
    lateral_g: float = 0.40    # sharp corner lateral accel threshold
    yaw_rate: float = 1.75     # rad/s for sharp corner at low speed
    roll_rate: float = 1.25    # rad/s instability proxy for two-wheelers
    jolt: float = 0.30         # net-accel-jitter ratio "instability"
    speed_kph: float = 110.0   # speeding threshold
    min_dur_s: float = 1.0     # minimum event duration accepted
    merge_gap_s: float = 1.5   # merge events separated by < this gap


DEFAULT_CONFIG = EventConfig()


def _g_scaled(cfg: EventConfig, speed_kph: float) -> EventConfig:
    """Return a speed-adapted copy of the thresholds.

    Lower speeds -> tighter absolute thresholds (a sharp turn at 15 km/h is
    as harsh as a big sway at 60 km/h); higher speeds relax corner thresholds
    because road curvature is less severe, but braking thresholds stay tight.
    """
    s = max(speed_kph, 10.0)
    f = np.clip(s / 40.0, 0.7, 2.2)
    scaled = dataclasses.replace(
        cfg,
        lateral_g=cfg.lateral_g * (0.6 + 0.4 * f),
        yaw_rate=cfg.yaw_rate * (0.6 + 0.4 * f),
        roll_rate=cfg.roll_rate * (0.6 + 0.4 * f),
    )
    return scaled


def _sev(x: float, lo: float, hi: float) -> float:
    return float(np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0))


def analyze_trip(
    lin_acc: np.ndarray,        # (T, 3) m/s^2, gravity-removed
    gyro: np.ndarray,           # (T, 3) rad/s
    speed: Optional[np.ndarray] = None,  # (T,) km/h
    fs: float = 50.0,
    cfg: EventConfig = DEFAULT_CONFIG,
    heading_axis: int = 2,      # device-relative vertical; set per mount
) -> List[DrivingEvent]:
    """Run the event detector over a trip. Returns confirmed DrivingEvents.

    Heuristics (device frame, 3-axis):
      * longitudinal accel ~ projection of lin_acc onto heading_axis
      * lateral accel ~ in-plane magnitude orthogonal to heading
      * yaw/roll rates from gyro about the heading-representative axes
    A `None` gyro/acc channel simply disables the associated detector.
    """
    T = len(lin_acc)
    if speed is None:
        speed = np.zeros(T)
    events: List[DrivingEvent] = []
    norm = np.linalg.norm(lin_acc, axis=1)

    active: Optional[DrivingEvent] = None

    def close_active(t_now: float) -> None:
        nonlocal active
        if active is None:
            return
        active.end = t_now
        if active.end - active.start >= cfg.min_dur_s:
            events.append(active)
        active = None

    for t in range(T):
        t_s = t / fs
        v = max(speed[t], 0.0)
        sc = _g_scaled(cfg, v)
        g = 9.81

        signed = float(lin_acc[t, heading_axis]) / g if heading_axis < lin_acc.shape[1] else 0.0
        lat_acc = float(np.hypot(
            *(np.delete(np.abs(lin_acc[t]), heading_axis, axis=0))) if lin_acc.shape[1] >= 3 else 0.0) / g
        yaw = abs(float(gyro[t, heading_axis])) if gyro is not None else 0.0
        roll = float(np.linalg.norm(np.delete(gyro[t], heading_axis, axis=0))) if gyro is not None else 0.0

        kind = None
        sev = 0.0
        if v > sc.speed_kph:
            kind = "speeding"
            sev = float(np.clip((v - sc.speed_kph) / (sc.speed_kph * 0.5), 0, 1))
        elif signed <= -sc.brake_lo_g:
            kind = "harsh_brake"
            sev = _sev(-signed, sc.brake_lo_g, sc.brake_hi_g)
        elif signed >= sc.accel_lo_g:
            kind = "harsh_accel"
            sev = _sev(signed, sc.accel_lo_g, sc.accel_hi_g) * 0.8
        elif lat_acc >= sc.lateral_g or yaw >= sc.yaw_rate:
            kind = "sharp_corner"
            sev = max(_sev(lat_acc, sc.lateral_g, sc.lateral_g * 1.5), _sev(yaw, sc.yaw_rate, sc.yaw_rate * 1.5))
        elif roll >= sc.roll_rate or norm[t] > 2.5 * g:
            kind = "instability"
            sev = max(_sev(roll, sc.roll_rate, sc.roll_rate * 2.0), float(np.clip(norm[t] / (4.0 * g), 0, 1)))

        if kind is not None:
            if active is not None and active.kind == kind:
                active.end = t_s
                active.severity = max(active.severity, sev)
            else:
                close_active(t_s)
                active = DrivingEvent(kind=kind, start=t_s, end=t_s, severity=sev)
        else:
            close_active(t_s)

    close_active(T / fs)

    merged: List[DrivingEvent] = []
    for ev in events:
        if merged and ev.kind == merged[-1].kind and ev.start - merged[-1].end <= cfg.merge_gap_s:
            merged[-1].end = ev.end
            merged[-1].severity = max(merged[-1].severity, ev.severity)
        else:
            merged.append(ev)
    return merged


def summarize(events: List[DrivingEvent]) -> Dict[str, Dict[str, float]]:
    """Count and severity-summarize events by kind."""
    out: Dict[str, Dict[str, float]] = {}
    kinds = {}
    for ev in events:
        kinds.setdefault(ev.kind, []).append(ev.severity)
    for k, sevs in kinds.items():
        out[k] = {"count": len(sevs), "max_severity": max(sevs), "mean_severity": float(np.mean(sevs))}
    return out