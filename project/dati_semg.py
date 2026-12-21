"""Cache locali allineate delle finestre e delle feature A2."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from iomtlab import config
from iomtlab.io import save_windows
from feature_semg import FEATURE_NAMES
from loader import load_with_metadata
from partizioni import TEST


WORK = config.REPO_ROOT / "work"
WINDOWS = WORK / "windows.npz"
METADATA = WORK / "window_metadata.csv"
FEATURES = WORK / "rf48_features.npz"
WINDOW_KEYS = ["ID", "Test", "Gait", "start", "Status"]


def prepare_inputs(path: Path | None = None):
    """Regenerate the three inputs from one pass over the CSV."""
    windows, meta = load_with_metadata(path, with_features=True)
    WORK.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="semg-", dir=WORK) as tmp:
        staging = Path(tmp)
        save_windows(staging / WINDOWS.name, windows)
        meta.to_csv(staging / METADATA.name, index=False)
        np.savez_compressed(staging / FEATURES.name, X=windows["features"], columns=FEATURE_NAMES,
                            ID=meta.ID.to_numpy(dtype=str), Test=meta.Test.to_numpy(dtype=str),
                            Gait=meta.Gait.to_numpy(dtype=str), start=meta.start.to_numpy(dtype=np.int64),
                            Status=meta.Status.to_numpy(dtype=str))
        for destination in (WINDOWS, METADATA, FEATURES):
            (staging / destination.name).replace(destination)


def historical_order(meta):
    """Ordine usato nei fit originali: prima sviluppo, poi test storico."""
    test = meta.ID.isin(TEST).to_numpy()
    return np.r_[np.flatnonzero(~test), np.flatnonzero(test)]


def read_metadata():
    meta = pd.read_csv(METADATA, dtype={"ID": str})
    if len(meta) != config.N_REFERENCE_WINDOWS or meta.duplicated(WINDOW_KEYS[:-1]).any():
        raise ValueError("Metadati incompatibili con il dataset A2.")
    return meta


def read_features(meta, order):
    with np.load(FEATURES, allow_pickle=False) as data:
        pd.testing.assert_frame_equal(pd.DataFrame({key: data[key] for key in WINDOW_KEYS}), meta[WINDOW_KEYS],
                                      check_dtype=False)
        if list(data["columns"]) != FEATURE_NAMES or data["X"].shape != (len(meta), len(FEATURE_NAMES)):
            raise ValueError("Feature RF48 incompatibili con i metadati.")
        return data["X"][order]
