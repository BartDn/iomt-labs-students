"""A binary format for one window of the course pipeline.


    offset  size  field   type     meaning
    0       4     seq     uint32   window counter, from 0
    4       4     t0_ms   uint32   time of the first sample, ms from the start
    8       2     n       uint16   samples per channel
    10      1     ch      uint8    channels
    11      2*n*ch        int16    samples, sample-major: s0c0 s0c1 .. s0c5 s1c0 ..

All fields are big-endian. The samples are the six channels of the pipeline
(3 accelerometer, 3 gyroscope) quantised to int16 against the full scale of
the device (config.FULL_SCALE):

    code = round(value / lsb),   lsb = full_scale / 32767

Saturates at ±32767 (a wrapping cast would turn +9 g negative). The full scale is not sent.
"""
from __future__ import annotations

import json
import struct

import numpy as np

from iomtlab.config import FULL_SCALE, N_CHANNELS

__all__ = ["WINDOW_HEADER", "lsb", "pack_window", "unpack_window",
           "encode_json", "encode_float32", "synthetic_window",
           "DECISION", "pack_decision", "unpack_decision"]

#: The 11-byte header: seq, t0_ms, n, ch.
WINDOW_HEADER = struct.Struct("!IIHB")
INT16_MAX = 32767


def lsb(device: str = "sp") -> np.ndarray:
    """Quantisation step of each of the six channels, in m/s^2 and rad/s."""
    fs = FULL_SCALE[device]
    return np.array([fs["acc"]] * 3 + [fs["gyro"]] * 3) / INT16_MAX


def pack_window(seq: int, t0_ms: int, X: np.ndarray, device: str = "sp") -> bytes:
    """Window X (n, 6) → 11-byte header + int16 samples, big-endian."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != N_CHANNELS:
        raise ValueError(f"attesa una finestra (n, {N_CHANNELS}), arrivata {X.shape}")
    q = np.clip(np.round(X / lsb(device)), -INT16_MAX, INT16_MAX).astype(">i2")
    head = WINDOW_HEADER.pack(int(seq), int(t0_ms), X.shape[0], X.shape[1])
    # sample-major
    return head + q.tobytes(order="C")


def unpack_window(b: bytes, device: str = "sp") -> tuple[int, int, np.ndarray]:
    """Inverse of pack_window: (seq, t0_ms, X) in physical units."""
    seq, t0, n, ch = WINDOW_HEADER.unpack_from(b, 0)
    body = b[WINDOW_HEADER.size:]
    if len(body) != 2 * n * ch:
        raise ValueError(f"l'intestazione annuncia {n}x{ch} campioni ({2 * n * ch} byte), "
                         f"il corpo ne ha {len(body)}")
    q = np.frombuffer(body, dtype=">i2").reshape(n, ch)
    return seq, t0, q.astype(np.float64) * lsb(device)[:ch]


def encode_json(seq: int, t0_ms: int, X: np.ndarray, decimals: int | None = None) -> bytes:
    """The same window as compact JSON bytes: {"seq":..,"t0":..,"x":[[..6..],..]}.

    With decimals=None each float is written with all the digits of Python's
    shortest round-trip repr, the json.dumps default.
    """
    X = np.asarray(X, dtype=np.float64)
    rows = X.tolist() if decimals is None else np.round(X, decimals).tolist()
    return json.dumps({"seq": int(seq), "t0": int(t0_ms), "x": rows},
                      separators=(",", ":")).encode()


def encode_float32(X: np.ndarray) -> bytes:
    """The samples alone as big-endian float32, no header: 4 bytes per value."""
    return np.asarray(X, dtype=">f4").tobytes(order="C")


def synthetic_window(n: int = 50, fs: float = 50.0, seed: int = 0) -> tuple[int, np.ndarray]:
    """One synthetic window of the course pipeline: (t0_ms, X) with X of shape (n, 6).

    Magnitudes of a phone in a pocket while walking; deterministic for a seed.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    w = 2 * np.pi * 1.8                       # 1.8 steps/s
    acc = np.c_[0.8 * np.sin(w * t), 1.2 * np.sin(w * t + 0.6),
                9.81 + 2.0 * np.sin(2 * w * t)]
    gyr = np.c_[0.4 * np.sin(w * t + 1.0), 0.2 * np.sin(w * t + 2.0),
                0.6 * np.sin(0.5 * w * t)]
    X = np.c_[acc + rng.normal(0, 0.05, acc.shape), gyr + rng.normal(0, 0.01, gyr.shape)]
    return 2000, X


#: One decision of the node: t_ms uint32, class uint8, confidence in % uint8.
DECISION = struct.Struct("!IBB")


def pack_decision(t_ms: int, label: int, confidence: float) -> bytes:
    """One decision in 6 bytes, big-endian: time in ms (uint32, modulo 2**32),
    class (uint8) and confidence rounded to whole percent (uint8, 0-100)."""
    pct = int(round(100 * min(max(float(confidence), 0.0), 1.0)))
    return DECISION.pack(int(t_ms) % 2**32, int(label), pct)


def unpack_decision(b: bytes) -> tuple[int, int, float]:
    """Inverse of pack_decision: (t_ms, label, confidence in [0, 1])."""
    t, c, pct = DECISION.unpack(b)
    return t, c, pct / 100
