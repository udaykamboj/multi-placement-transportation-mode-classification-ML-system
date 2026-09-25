"""Behavior layer package: rule-based harsh-driving/riding event detection.

Usage:
    from src.behavior import analyze_trip, EventConfig, summarize

    events = analyze_trip(lin_acc, gyro, speed, fs=50.0,
                          heading_axis=2)   # heading_axis depends on device mount
    summary = summarize(events)
"""

from src.behavior.events import DEFAULT_CONFIG, DrivingEvent, EventConfig, analyze_trip, summarize  # noqa: F401
from src.behavior.signal import gravity_compensate, windowed  # noqa: F401