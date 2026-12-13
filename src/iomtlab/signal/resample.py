"""Resampling onto a uniform grid, and a zero-phase low-pass filter (Lab 2).

TUG: about 102.5 Hz on the phone, 104.3 Hz on the watch, with jitter; everything downstream needs a uniform grid.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from iomtlab.config import SENSOR_CHANNELS, TARGET_HZ


def resample_to_hz(df: pd.DataFrame, target_hz: float = TARGET_HZ
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample one recording at target_hz: channels interpolated linearly, label of the last raw sample
    not after each grid time. Returns t (N,) s from the first sample, X (N, 6) float32, y (N,)."""
    # 1. time in s from 0
    t_raw = df["timestamp"].to_numpy(dtype=np.float64) / 1000.0
    t_raw = t_raw - t_raw[0]
    # uniform grid, not past the last sample
    t_new = np.arange(0.0, t_raw[-1], 1.0 / target_hz)

    # 2. channels: linear interpolation
    X_raw = df[SENSOR_CHANNELS].to_numpy(dtype=np.float64)
    X_new = np.stack(
        [np.interp(t_new, t_raw, X_raw[:, c]) for c in range(X_raw.shape[1])],
        axis=1,
    ).astype(np.float32)

    # 3. labels: the last raw sample at or before each grid time (searchsorted, side="right", minus 1)
    #    s01_01: grid 0.76 s → sample at 0.749 s → SEATED; grid 0.78 s → sample at 0.768 s → STANDING_UP
    y_raw = df["label"].to_numpy()
    idx = np.clip(np.searchsorted(t_raw, t_new, side="right") - 1, 0, len(y_raw) - 1)

    return t_new, X_new, y_raw[idx]

def lowpass_ma(X: np.ndarray, cutoff_hz: float, fs: float = TARGET_HZ) -> np.ndarray:
    """Zero-phase moving average of round(fs / cutoff_hz) samples on X (N, C): gravity from the dynamic part."""
    n = max(1, int(round(fs / cutoff_hz)))
    kernel = np.ones(n) / n
    out = np.empty_like(X, dtype=np.float32)
    for c in range(X.shape[1]):
        fwd = np.convolve(X[:, c], kernel, mode="same")                # forward
        # backward: cancels the delay
        out[:, c] = np.convolve(fwd[::-1], kernel, mode="same")[::-1]
    return out


def on_grid(df: pd.DataFrame, grid_ms: np.ndarray) -> pd.DataFrame:
    """One recording at the times grid_ms (UNIX ms): channels interpolated, label of the last sample not after.
    No extrapolation: ValueError if the grid leaves the data."""
    t = df["timestamp"].to_numpy(dtype=np.float64)
    g = np.asarray(grid_ms, dtype=np.float64)
    if len(g) == 0 or g[0] < t[0] or g[-1] > t[-1]:
        raise ValueError("la griglia esce dall'intervallo dei dati: niente estrapolazione")
    out = {"timestamp": g}
    for c in SENSOR_CHANNELS:
        out[c] = np.interp(g, t, df[c].to_numpy(dtype=np.float64))
    idx = np.clip(np.searchsorted(t, g, side="right") - 1, 0, len(t) - 1)
    out["label"] = df["label"].to_numpy()[idx]
    return pd.DataFrame(out)
