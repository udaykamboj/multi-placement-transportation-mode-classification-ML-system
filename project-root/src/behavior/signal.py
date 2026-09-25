"""Signal processing utilities for the behavior/telemetry layer.

Rules follow the physics-based scheme from the project plan:

    GPS        -> speed, speed change
    accelerometer -> longitudinal/lateral acceleration
    gyroscope   -> angular velocity (yaw/pitch/roll rates)

All functions operate on numpy arrays of shape (T, C) or 1-D sensor traces and
are intentionally dependency-light (numpy only) so they can run on-device.
"""

import numpy as np


def gravity_compensate(acc: np.ndarray, alpha: float = 0.9) -> np.ndarray:
    """Remove the static gravity component from accelerometer samples.

    Complementary filter: low-pass on the raw trace estimates the gravity
    vector in device frame at each sample; subtract it to get linear (user)
    acceleration.  `acc` shape (T, 3), returns linear acc (T, 3).
    """
    grav = np.zeros((acc.shape[0], 3), dtype=acc.dtype)
    g = acc[0].copy()
    for t in range(acc.shape[0]):
        g = alpha * g + (1.0 - alpha) * acc[t]
        grav[t] = g
    return acc - grav


def spike_reject(x: np.ndarray, thresh_g: float = 12.0) -> np.ndarray:
    """Replace samples whose norm exceeds `thresh_g` (in g's, ~9.8 m/s^2)."""
    y = x.copy()
    norm = np.linalg.norm(x, axis=-1)
    clip = norm > thresh_g * 9.8
    if clip.any():
        good = np.where(~clip)[0]
        for t in np.where(clip)[0]:
            near = good[np.argmin(np.abs(good - t))] if len(good) else t
            y[t] = x[near]
    return y


def median_filter(x: np.ndarray, k: int = 5) -> np.ndarray:
    from scipy.ndimage import median_filter as _mf

    return _mf(x, size=(k, 1))


def moving_average(x: np.ndarray, k: int = 8) -> np.ndarray:
    pad = k // 2
    if pad == 0:
        return x
    padded = np.concatenate([np.repeat(x[:1], pad, axis=0), x, np.repeat(x[-1:], pad, axis=0)])
    kernel = np.ones((k, 1)) / k
    return np.convolve(padded[:, 0], kernel[:, 0], mode="valid").reshape(-1, 1) if x.shape[1] == 1 else x


def net_acc_sample_ratio(x: np.ndarray, axis: int = -1) -> float:
    """Mean |d(norm_lin_acc)/dt| / |norm_lin_acc| over the trace; jolty-ness proxy."""
    lin = np.linalg.norm(x, axis=axis)
    if lin.std() < 1e-6:
        return 0.0
    d = np.abs(np.diff(lin))
    return float(d.mean() / max(lin.mean() * 9.8, 1.0))


def windowed(x: np.ndarray, win: int, hop: int) -> np.ndarray:
    n = (len(x) - win) // hop + 1
    return np.stack([x[i * hop : i * hop + win] for i in range(n)])