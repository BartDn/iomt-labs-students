"""Windows, folds and network input (Labs 4-8, project). The TUG files are rebuilt when missing."""
from __future__ import annotations

import numpy as np
import torch

from iomtlab.config import REPO_ROOT

__all__ = ["WINDOWS_FILE", "load_reference_windows", "reference_split", "train_test_masks",
           "to_input", "logits_of"]

#: TUG phone windows, physical units.
WINDOWS_FILE = REPO_ROOT / "work" / "windows.npz"


def load_reference_windows(path=None, device: str = "sp") -> dict:
    """The windows of work/windows.npz: dict with X (W, T, C) float32, y, subject, purity.

    For TUG the file is built if missing; for any other dataset it must come from the loader.
    """
    from pathlib import Path
    from iomtlab.spec import active
    S = active()
    p = Path(path or S.work() / "windows.npz")
    if not p.exists() and S.name != "tug":
        raise FileNotFoundError(f"{p} non c'è: esegui prima project/loader.py (passo 2), che scrive le finestre "
                                f"con io.save_windows")
    if not p.exists():
        from iomtlab.io import save_windows
        from iomtlab.signal import build_windows
        p.parent.mkdir(parents=True, exist_ok=True)
        save_windows(p, build_windows(device, 50, 25))
    d = np.load(p, allow_pickle=False)
    return {"X": d["X"], "y": d["y"], "subject": d["subject"].astype(object),
            "purity": d["purity"]}


def reference_split(path=None, subjects=None) -> dict:
    """The folds of work/split.json, written by save_reference_split if missing (subjects: from the windows)."""
    from pathlib import Path
    from iomtlab.io import load_split
    from iomtlab.spec import active
    from iomtlab.train.compare import save_reference_split
    p = Path(path or active().work() / "split.json")
    if p.exists():
        return load_split(p)
    if subjects is None:
        subjects = load_reference_windows()["subject"]
    return save_reference_split(subjects, path=p)


def train_test_masks(subject, split=None, test_fold: int = 0):
    """(train_mask, test_mask) over subject: fold test_fold in test, the other folds in training."""
    split = split or reference_split()
    subject = np.asarray(subject, dtype=object).astype(str)
    te = np.isin(subject, np.asarray(split["folds"][test_fold], dtype=str))
    return ~te, te


def to_input(X, device: str | None = None) -> torch.Tensor:
    """Windows (W, T, C) in physical units → network input (W, C, T) float32.

    With FULL_SCALE = None (projects) the values are not changed. With a full scale (TUG) each channel is
    divided by it and clipped to [-1, 1]; values above it are lost (experiments_nn.clipped_share counts them).
    """
    from iomtlab.spec import active
    X = np.asarray(X, dtype=np.float32)
    fs = np.asarray(active().scale(device), dtype=np.float32)
    if X.shape[-1] != len(fs):
        raise ValueError(f"le finestre hanno {X.shape[-1]} canali, il dataset attivo "
                         f"«{active().name}» ne dichiara {len(fs)}")
    flat = X if active().full_scale is None else np.clip(X / fs, -1.0, 1.0)
    return torch.from_numpy(np.ascontiguousarray(flat.transpose(0, 2, 1)))


@torch.no_grad()
def logits_of(model, X, batch: int = 512, device: str | None = None) -> np.ndarray:
    """Logits (W, K) of model on X: (W, T, C) in physical units (scaled for device), or a tensor (W, C, T)."""
    x = X if isinstance(X, torch.Tensor) else to_input(X, device)
    model.eval()
    return torch.cat([model(x[i:i + batch]) for i in range(0, len(x), batch)]).numpy()
