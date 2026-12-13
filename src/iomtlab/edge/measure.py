"""Measured on the model (not estimated): bytes on disk, time per window, non-zero weights."""
from __future__ import annotations

import statistics
import tempfile
import time
from pathlib import Path

import torch
import torch.nn as nn

__all__ = ["size_on_disk", "time_per_window", "nonzero_params"]


def size_on_disk(model: nn.Module) -> int:
    """Bytes of torch.save(model.state_dict())."""
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save(model.state_dict(), tmp)
        return tmp.stat().st_size
    finally:
        tmp.unlink(missing_ok=True)


@torch.no_grad()
def time_per_window(model: nn.Module, x: torch.Tensor, n: int = 200,
                    warmup: int = 20, repeats: int = 5) -> dict:
    """Seconds per call on one window (C, T) or (1, C, T): warmup, then repeats × n timed calls.

    Returns median_s, min_s, max_s, spread, n, repeats. Laptop time: compare models on the same machine only.
    """
    if x.dim() == 2:
        x = x.unsqueeze(0)
    if x.shape[0] != 1:                      # one window at a time, as on the node
        raise ValueError(f"serve una finestra sola, x ha un lotto di {x.shape[0]}")
    model.eval()
    for _ in range(warmup):
        model(x)
    runs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(n):
            model(x)
        runs.append((time.perf_counter() - t0) / n)
    return {"median_s": statistics.median(runs),
            "min_s": min(runs), "max_s": max(runs),
            "spread": (max(runs) - min(runs)) / max(statistics.median(runs), 1e-12),
            "n": n, "repeats": repeats}


def nonzero_params(model: nn.Module) -> dict:
    """total, nonzero, zero_fraction, pruning_active; with pruning still attached counts orig * mask."""
    total = nz = 0
    active = False
    active = any(hasattr(mod, "weight_mask") for mod in model.modules())
    if not active:
        for p in model.parameters():
            total += p.numel()
            nz += int(torch.count_nonzero(p).item())
    else:
        for mod in model.modules():
            if hasattr(mod, "weight_mask"):
                w = mod.weight_orig * mod.weight_mask
                total += w.numel()
                nz += int(torch.count_nonzero(w).item())
            else:
                for p in mod.parameters(recurse=False):
                    total += p.numel()
                    nz += int(torch.count_nonzero(p).item())
    return {"total": total, "nonzero": nz,
            "zero_fraction": 1.0 - nz / max(total, 1),
            "pruning_active": active}
