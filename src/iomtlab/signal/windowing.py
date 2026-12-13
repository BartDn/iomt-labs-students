"""Windowing, labels and full-scale normalisation."""

from __future__ import annotations

import numpy as np

from iomtlab.config import FULL_SCALE, LABEL_MAP, WINDOW_SHIFT, WINDOW_SIZE


def normalize_full_scale(X: np.ndarray, device: str) -> np.ndarray:
    """X (N, 6) divided by the declared full scale of device and clipped to [-1, 1], float32."""
    if device not in FULL_SCALE:
        raise ValueError(f"dispositivo sconosciuto: {device}")
    acc = FULL_SCALE[device]["acc"]
    gyro = FULL_SCALE[device]["gyro"]
    out = np.asarray(X, dtype=np.float32).copy()
    out[:, 0:3] = np.clip(out[:, 0:3] / acc, -1.0, 1.0)
    out[:, 3:6] = np.clip(out[:, 3:6] / gyro, -1.0, 1.0)
    return out


def encode_labels(y: np.ndarray) -> np.ndarray:
    """Text labels to int64 class indices, following config.LABEL_MAP; KeyError on an unknown label."""
    return np.array([LABEL_MAP[str(v)] for v in y], dtype=np.int64)


def make_windows(X: np.ndarray, y: np.ndarray,
                 size: int = WINDOW_SIZE, shift: int = WINDOW_SHIFT
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cut X (N, C) and labels y (N,) into windows of size samples, step shift.

    Returns Xw (W, size, C) float32, yw (W,) majority label (ties: smaller label), purity (W,) share of samples
    with label yw. Empty arrays if N < size.
    """
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    n = len(y)
    if n < size:
        return (np.empty((0, size, X.shape[1]), np.float32),
                np.empty((0,), np.int64),
                np.empty((0,), np.float32))

    n_win = (n - size) // shift + 1
    Xw = np.empty((n_win, size, X.shape[1]), dtype=np.float32)
    yw = np.empty(n_win, dtype=np.int64)
    purity = np.empty(n_win, dtype=np.float32)

    for i in range(n_win):
        s = i * shift
        seg_y = y[s:s + size]
        counts = np.bincount(seg_y)
        Xw[i] = X[s:s + size]
        # ties: the smaller label
        yw[i] = int(counts.argmax())
        purity[i] = counts.max() / size

    return Xw, yw, purity


def label_window(y_seg, min_purity: float = 0.8) -> tuple[int, bool]:
    """(majority label, purity >= min_purity) of one window; ties: the smaller label."""
    vals, counts = np.unique(np.asarray(y_seg), return_counts=True)
    k = int(np.argmax(counts))
    return int(vals[k]), bool(counts[k] / counts.sum() >= min_purity)
