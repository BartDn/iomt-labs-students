"""Files passed from one lab to the next; save_* returns the path, load_* raises ValueError if inconsistent.

    features   feature matrix, labels, names, subject (.npz)   Lab 2 -> 3
    windows    windows, labels, subject, purity (.npz)         Lab 2 -> 4-8, project
    split      subject folds and seed (.json)                  Lab 3 -> 4, project
    model      weights, cost profile, results (.pt)            Lab 4 -> 5, 6
    curve      measured curve and two energy constants (.json) Lab 6 -> 7
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from iomtlab.config import N_CLASSES

__all__ = [
    "save_features", "load_features", "save_windows",
    "save_split", "load_split",
    "save_model", "load_model",
    "save_curve", "load_curve", "fold_masks",
]


def _p(path) -> Path:
    """path as a Path; parent folder created."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


# ══════════════════════════════════════════════════ features
def save_features(path, X: np.ndarray, y: np.ndarray, names, subject) -> Path:
    """Save X (n, d) float32, y (n,) int64, names (d), subject (n,) to path (.npz)."""
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    names = np.asarray(names, dtype=object)
    subject = np.asarray(subject, dtype=object)
    if X.ndim != 2:
        raise ValueError(f"X deve essere (n, d), non {X.shape}")
    if not (len(X) == len(y) == len(subject)):
        raise ValueError(
            f"lunghezze diverse: X {len(X)}, y {len(y)}, subject {len(subject)}")
    if len(names) != X.shape[1]:
        raise ValueError(f"{len(names)} nomi per {X.shape[1]} colonne")
    p = _p(path).with_suffix(".npz")
    np.savez_compressed(p, X=X, y=y, names=names, subject=subject)
    return p


def save_windows(path, W: dict) -> Path:
    """Save X (W, T, C) float32, y int64, subject str, purity to path (.npz); other keys are dropped."""
    X = np.asarray(W["X"], dtype=np.float32)
    y = np.asarray(W["y"], dtype=np.int64)
    sub = np.asarray(W["subject"]).astype(str)
    pur = np.asarray(W["purity"], dtype=np.float32)
    if X.ndim != 3 or not (len(X) == len(y) == len(sub) == len(pur)):
        raise ValueError(f"forme incoerenti: X {X.shape}, y {y.shape}, subject {sub.shape}, "
                         f"purity {pur.shape}")
    p = _p(path).with_suffix(".npz")
    np.savez_compressed(p, X=X, y=y, subject=sub, purity=pur)
    return p


def load_features(path) -> dict:
    """Load a file of save_features: dict with X, y, names (list), subject."""
    # names and subject are object arrays
    d = np.load(Path(path).with_suffix(".npz"), allow_pickle=True)
    for k in ("X", "y", "names", "subject"):
        if k not in d:
            raise ValueError(f"{path}: manca '{k}', non è un file scritto da save_features")
    X, y = d["X"], d["y"]
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError(f"{path}: forme incoerenti, X {X.shape}, y {y.shape}")
    from iomtlab.spec import active
    K = active().n_classes
    if y.min() < 0 or y.max() >= K:
        raise ValueError(f"{path}: etichette fuori da [0, {K})")
    return {"X": X, "y": y, "names": list(d["names"]),
            "subject": np.asarray(d["subject"], dtype=object)}


# ══════════════════════════════════════════════════ split
def save_split(path, folds, subjects, seed: int) -> Path:
    """Save folds (lists of subject ids, a partition of subjects) and seed to path (.json)."""
    folds = [list(map(str, f)) for f in folds]
    subs = sorted(map(str, subjects))
    seen = [s for f in folds for s in f]
    if sorted(seen) != subs:
        raise ValueError(
            "le pieghe non partizionano i soggetti: "
            f"{len(seen)} assegnazioni per {len(subs)} soggetti")
    p = _p(path).with_suffix(".json")
    p.write_text(json.dumps({"folds": folds, "subjects": subs, "seed": seed},
                            indent=1))
    return p


def load_split(path) -> dict:
    """Load a file of save_split: dict with folds, subjects, seed."""
    d = json.loads(Path(path).with_suffix(".json").read_text())
    folds = d["folds"]
    flat = [s for f in folds for s in f]
    if len(flat) != len(set(flat)):
        raise ValueError(f"{path}: un soggetto compare in due pieghe")
    return d


def fold_masks(split: dict, subject: np.ndarray):
    """Yield (train_mask, test_mask) over subject for each fold of split."""
    subject = np.asarray(subject, dtype=object).astype(str)
    for part in split["folds"]:
        test = np.isin(subject, np.asarray(part, dtype=str))
        yield ~test, test


# ══════════════════════════════════════════════════ model
def save_model(path, model, cost=None, results=None, note: str = "") -> Path:
    """Save weights, cost (ModelCost or dict) and results in one .pt file."""
    import torch
    p = _p(path).with_suffix(".pt")
    payload = {
        "state_dict": model.state_dict(),
        "class_name": type(model).__name__,
        "cost": cost.to_dict() if hasattr(cost, "to_dict") else cost,
        "results": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                    for k, v in (results or {}).items()},
        "note": note,
    }
    torch.save(payload, p)
    return p


def load_model(path, model=None):
    """Load a file of save_model; with model, load the weights into it (same class only) and return it as "model"."""
    import torch
    p = Path(path).with_suffix(".pt")
    # the file also holds dicts and strings
    payload = torch.load(p, map_location="cpu", weights_only=False)
    if model is not None:
        want = type(model).__name__
        got = payload.get("class_name")
        if got and got != want:
            raise ValueError(f"{p.name} contiene un {got}; il modello passato è un {want}")
        model.load_state_dict(payload["state_dict"])
        payload["model"] = model
    return payload


# ══════════════════════════════════════════════════ curve
def save_curve(path, rows, e_head_J: float, e_link_J: float,
               columns=("threshold", "q", "energy_J", "accuracy")) -> Path:
    """Save rows (one value per column) with e_head_J and e_link_J to path (.json)."""
    rows = [list(map(float, r)) for r in rows]
    if any(len(r) != len(columns) for r in rows):
        raise ValueError(f"ogni riga deve avere {len(columns)} valori")
    p = _p(path).with_suffix(".json")
    p.write_text(json.dumps({"columns": list(columns), "rows": rows,
                             "e_head_J": float(e_head_J),
                             "e_link_J": float(e_link_J)}, indent=1))
    return p


def load_curve(path) -> dict:
    """Load a file of save_curve as a dict."""
    d = json.loads(Path(path).with_suffix(".json").read_text())
    for k in ("columns", "rows", "e_head_J", "e_link_J"):
        if k not in d:
            raise ValueError(f"{path}: manca '{k}', non è un file scritto da save_curve")
    return d
