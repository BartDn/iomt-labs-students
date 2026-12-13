"""The TUG test as a measuring instrument (block 6.1).

  phase_table                         contiguous phases of a recording
  phase_boundaries, phase_durations   from one label per window
  read_* functions                    results of the deployed system and of the video reference
                                      (format of github.com/matey97/thesis, chapter4)
  quantisation_budget                 uncertainty due to the window step (GUM, JCGM 100:2008)
"""
from __future__ import annotations


import json
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "PHASES", "BATTERY_MAH",
    "phase_table", "phase_boundaries", "phase_durations",
    "load_system_results", "load_reference_results", "quantisation_budget",
]

#: In time order; the two walks and the two turns share a label.
PHASES = ["standing_up", "first_walk", "first_turn", "second_walk",
          "second_turn", "sitting_down"]

#: mAh, Matey-Sanz et al., IEEE JBHI 2024, §II-D (block 5.1).
BATTERY_MAH = {"sp": 5160, "sw": 580}


# ══════════════════════════════════ 1-2. from labels to phases and boundaries
def phase_table(df: pd.DataFrame) -> pd.DataFrame:
    """Contiguous phases from per-sample labels: label, t0, t1 (ms), dur_s (first to last sample), n."""
    # segment counter: increments where the label changes
    seg = df["label"].ne(df["label"].shift()).cumsum()
    out = (df.groupby(seg, sort=True)
             .agg(label=("label", "first"), t0=("timestamp", "first"),
                  t1=("timestamp", "last"), n=("label", "size"))
             .reset_index(drop=True))
    out["dur_s"] = (out["t1"] - out["t0"]) / 1000.0
    return out[["label", "t0", "t1", "dur_s", "n"]]


def phase_boundaries(labels, step_s: float, min_run: int = 1) -> list[dict]:
    """Phases from one label per window (step_s apart); runs shorter than min_run merge into the previous.

    Returns dicts with label, start_idx, end_idx (exclusive), start_s, end_s, duration_s, n_windows.
    """
    labels = list(labels)
    if not labels:
        return []
    runs = []
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            runs.append((labels[start], start, i))   # label, start, end (exclusive)
            start = i
    if min_run > 1:
        merged = []
        for lab, a, b in runs:
            if merged and (b - a) < min_run:
                merged[-1] = (merged[-1][0], merged[-1][1], b)
            else:
                merged.append((lab, a, b))
        runs = merged
    out = []
    for lab, a, b in runs:
        out.append({
            "label": lab, "start_idx": int(a), "end_idx": int(b),
            "start_s": a * step_s, "end_s": b * step_s,
            "duration_s": (b - a) * step_s, "n_windows": int(b - a),
        })
    return out


def phase_durations(labels, step_s: float, min_run: int = 1) -> dict:
    """total_s, by_activity_s (runs with the same label summed), n_runs."""
    runs = phase_boundaries(labels, step_s, min_run)
    acc: dict = {}
    for r in runs:
        acc[r["label"]] = acc.get(r["label"], 0.0) + r["duration_s"]
    total = sum(r["duration_s"] for r in runs)
    return {"total_s": total, "by_activity_s": acc, "n_runs": len(runs)}


# ══════════════════════════════════ 3. results of the study
def load_system_results(path) -> pd.DataFrame:
    """Deployed-system results (sNN_sw.json, sNN_sp.json): one row per execution, seconds; failed → NaN."""
    path = Path(path)
    raw = json.loads(path.read_text())
    rows = []
    for i, r in enumerate(raw):
        res = r.get("activitiesResults") or {}
        # -1: failed execution
        row = {"execution": i + 1,
               "duration": np.nan if r.get("duration", -1) in (-1, None)
               else r["duration"] / 1000.0,
               "successful": bool(r.get("successful", False))}
        steps = []
        for ph in PHASES:
            v = res.get(ph.upper())
            if isinstance(v, dict) and v.get("duration") is not None:
                row[ph] = v["duration"] / 1000.0
                n = (v.get("end") or 0) - (v.get("start") or 0)   # window indices
                if n > 0:
                    steps.append(v["duration"] / n / 1000.0)
            else:
                row[ph] = np.nan
        row["window_step_s"] = float(np.median(steps)) if steps else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def load_reference_results(path) -> pd.DataFrame:
    """Video reference (sNN_results.csv): durations in s per execution, NaN for missing boundaries.

        duration      = sit_end   - stand_start
        standing_up   = stand_end - stand_start
        first_walk    = turn1_start - stand_end
        first_turn    = turn1_end - turn1_start
        second_walk   = turn2_start - turn1_end
        second_turn   = turn2_end - turn2_start
        sitting_down  = sit_end   - turn2_end
    """
    df = pd.read_csv(path, converters={"phase": lambda x: x.strip()})
    df["t"] = pd.to_datetime(dict(
        year=df.year, month=df.month, day=df.day,
        hour=df.hour, minute=df.minute, second=df.second,
        microsecond=df.ms * 1000))
    df = df.set_index(["execution", "phase"])["t"]
    rows = []
    for ex, g in df.groupby(level=0):
        def at(name):
            try:
                return g.loc[(ex, name)]
            except KeyError:
                return pd.NaT

        def dt(a, b):
            x, y = at(a), at(b)
            return np.nan if pd.isna(x) or pd.isna(y) else (y - x).total_seconds()

        rows.append({
            "execution": ex,
            "duration": dt("stand_start", "sit_end"),
            "standing_up": dt("stand_start", "stand_end"),
            "first_walk": dt("stand_end", "turn1_start"),
            "first_turn": dt("turn1_start", "turn1_end"),
            "second_walk": dt("turn1_end", "turn2_start"),
            "second_turn": dt("turn2_start", "turn2_end"),
            "sitting_down": dt("turn2_end", "sit_end"),
        })
    return pd.DataFrame(rows)


# ══════════════════════════════════ 4. uncertainty budget
def quantisation_budget(step_s: float, k: float = 2.0) -> dict:
    """Uncertainty of a duration from boundary quantisation only (GUM, JCGM 100:2008, F.2.2.1):

        u(t_b) = step / sqrt(12),  u(T) = sqrt(2) u(t_b),  U(T) = k u(T)
    """
    u_b = step_s / np.sqrt(12)
    u_T = u_b * np.sqrt(2)
    return {"step_s": float(step_s),
            "u_boundary_s": float(u_b),
            "u_duration_s": float(u_T),
            "k": float(k),
            "U_duration_s": float(k * u_T)}
