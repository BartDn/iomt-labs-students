"""Timing of the acquisition (Lab 2): jitter, gaps, duplicates, and phone and watch on one time axis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class TimingReport:
    """Timing statistics of one recording. Intervals dt are in ms."""

    n_samples: int
    duration_s: float
    mean_hz: float
    median_dt_ms: float
    std_dt_ms: float
    p99_dt_ms: float
    max_dt_ms: float
    n_gaps: int          # intervals > 3 × median
    n_duplicates: int    # zero intervals

    @property
    def duplicate_fraction(self) -> float:
        """Share of intervals equal to 0, between 0 and 1."""
        return self.n_duplicates / max(self.n_samples - 1, 1)

    def __str__(self) -> str:
        return (
            f"{self.n_samples} campioni in {self.duration_s:.3f} s "
            f"({self.mean_hz:.1f} Hz)\n"
            f"  dt: mediana {self.median_dt_ms:.2f} ms, "
            f"sigma {self.std_dt_ms:.2f} ms, "
            f"p99 {self.p99_dt_ms:.2f} ms, max {self.max_dt_ms:.2f} ms\n"
            f"  buchi (dt > 3x mediana): {self.n_gaps}\n"
            f"  duplicati (dt = 0): {self.n_duplicates} "
            f"({100 * self.duplicate_fraction:.1f} %)"
        )


def timing_report(df: pd.DataFrame) -> TimingReport:
    """TimingReport of one recording (timestamps in ms; a gap is > 3 × median; std with ddof=0)."""
    dt = np.diff(df["timestamp"].to_numpy(dtype=np.float64))
    duration_s = (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]) / 1000.0
    median = float(np.median(dt))
    return TimingReport(
        n_samples=len(df),
        duration_s=duration_s,
        mean_hz=len(dt) / duration_s,
        median_dt_ms=median,
        std_dt_ms=float(np.std(dt)),
        p99_dt_ms=float(np.percentile(dt, 99)),
        max_dt_ms=float(np.max(dt)),
        n_gaps=int(np.sum(dt > 3 * median)),
        n_duplicates=int(np.sum(dt == 0)),
    )


def align_to_common_grid(df_sp: pd.DataFrame, df_sw: pd.DataFrame,
                         hz: float = 50.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Phone and watch on the same uniform grid at hz over the intersection of their time ranges."""
    from iomtlab.signal.resample import on_grid
    t0 = max(df_sp["timestamp"].iloc[0], df_sw["timestamp"].iloc[0])    # t0: the later of the two starts
    t1 = min(df_sp["timestamp"].iloc[-1], df_sw["timestamp"].iloc[-1])  # t1: the earlier of the two ends
    if t1 <= t0:
        raise ValueError("i due flussi non si sovrappongono")
    grid = np.arange(t0, t1, 1000.0 / hz)
    return on_grid(df_sp, grid), on_grid(df_sw, grid)


def delivery_regularity(df_sp: pd.DataFrame, df_sw: pd.DataFrame) -> dict:
    """Regularity of phone and watch: reports, median_dt_diff_ms, std_ratio and duplicate_ratio (phone / watch)."""
    a = timing_report(df_sp)
    b = timing_report(df_sw)
    return {
        "sp": a,
        "sw": b,
        "median_dt_diff_ms": a.median_dt_ms - b.median_dt_ms,
        "std_ratio": a.std_dt_ms / b.std_dt_ms if b.std_dt_ms else float("inf"),
        "duplicate_ratio": (a.duplicate_fraction / b.duplicate_fraction
                            if b.duplicate_fraction else float("inf")),
    }


def device_offset(df_sp: pd.DataFrame, df_sw: pd.DataFrame) -> dict:
    """Watch minus phone offsets (ms) at start and end, and durations (s), of one recording.

    Both clocks synchronised with NTP (Matey-Sanz et al., IEEE JBHI 2024, §II-C2).
    """
    return {
        "start_offset_ms": float(df_sw["timestamp"].iloc[0] - df_sp["timestamp"].iloc[0]),
        "end_offset_ms": float(df_sw["timestamp"].iloc[-1] - df_sp["timestamp"].iloc[-1]),
        "duration_sp_s": float(
            (df_sp["timestamp"].iloc[-1] - df_sp["timestamp"].iloc[0]) / 1000.0),
        "duration_sw_s": float(
            (df_sw["timestamp"].iloc[-1] - df_sw["timestamp"].iloc[0]) / 1000.0),
        "n_samples_sp": len(df_sp),
        "n_samples_sw": len(df_sw),
    }


def shift_clock(df: pd.DataFrame, offset_ms: float = 0.0, skew_ppm: float = 0.0) -> pd.DataFrame:
    """A copy of df with t' = t0 + (t - t0)(1 + ρ) + C, ρ = skew_ppm × 1e-6, C = offset_ms."""
    out = df.copy()
    t = out["timestamp"].to_numpy(dtype=np.float64)
    t0 = t[0]
    out["timestamp"] = t0 + (t - t0) * (1.0 + skew_ppm * 1e-6) + offset_ms
    return out


def label_agreement(df_sp: pd.DataFrame, df_sw: pd.DataFrame, offset_ms: float = 0.0,
                    skew_ppm: float = 0.0, hz: float = 50.0) -> float:
    """Share of common-grid instants where phone and watch labels agree, after shifting the watch clock."""
    a, b = align_to_common_grid(df_sp, shift_clock(df_sw, offset_ms, skew_ppm), hz)
    return float(np.mean(a["label"].to_numpy() == b["label"].to_numpy()))


def offset_after(skew_ppm: float, seconds: float) -> float:
    """Offset (ms) accumulated in seconds by a clock with skew_ppm (40 ppm: 144 ms per hour)."""
    return skew_ppm * 1e-6 * seconds * 1000.0
