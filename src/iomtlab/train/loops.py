"""Training and evaluation loops, seeds, class weights. Macro-F1 over all classes (absent ones count 0)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from sklearn.metrics import confusion_matrix, f1_score

from iomtlab.config import N_CLASSES


def set_seed(seed: int) -> None:
    """Seed Python's random, numpy and torch with the same seed."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def inverse_freq_weights(y: np.ndarray, n_classes: int | None = None) -> torch.Tensor:
    """Class weights ∝ 1 / frequency, mean 1, float32 tensor."""
    from iomtlab.spec import active
    n_classes = n_classes or active().n_classes
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    w = counts.sum() / (counts + 1e-8)
    # mean 1: same loss scale as without weights
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def effective_num_weights(y: np.ndarray, n_classes: int | None = None,
                          beta: float = 0.999) -> torch.Tensor:
    """Weights 1 / E_n, E_n = (1 - beta^n) / (1 - beta), summing to n_classes (Cui et al., CVPR 2019)."""
    from iomtlab.spec import active
    n_classes = n_classes or active().n_classes
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    eff = (1.0 - np.power(beta, counts)) / (1.0 - beta)
    w = 1.0 / np.maximum(eff, 1e-8)
    return torch.tensor(w / w.sum() * n_classes, dtype=torch.float32)


def train_epoch(model: nn.Module, loader: DataLoader,
                optimizer: torch.optim.Optimizer, criterion,
                device: torch.device) -> float:
    """One epoch; mean loss per batch. criterion(logits, y) -> scalar."""
    model.train()
    running = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)        # forward
        loss.backward()                      # gradients
        optimizer.step()                     # update
        running += loss.item()
    return running / max(1, len(loader))


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device
            ) -> tuple[np.ndarray, np.ndarray]:
    """(logits, true labels) over the whole loader, as numpy arrays, without gradient."""
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).cpu())
        labels.append(y)
    return torch.cat(logits).numpy(), torch.cat(labels).numpy()


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    """Dict with accuracy, macro_f1, per_class_f1 and confusion (matrix) over the loader."""
    logits, y_true = predict(model, loader, device)
    y_pred = logits.argmax(1)
    from iomtlab.spec import active
    labels = list(range(active().n_classes))
    # explicit labels: an absent class counts F1 = 0
    per_class = f1_score(y_true, y_pred, labels=labels, average=None,
                         zero_division=0)
    return {
        "accuracy": float((y_pred == y_true).mean()),
        "macro_f1": float(per_class.mean()),
        "per_class_f1": per_class,
        "confusion": confusion_matrix(y_true, y_pred, labels=labels),
    }


def fit(model: nn.Module, loader: DataLoader, epochs: int = 15,
        weights: torch.Tensor | None = None, lr: float = 1e-3,
        loss_fn=None, device: torch.device | None = None,
        seed: int | None = None, verbose: bool = False) -> list[float]:
    """Train with Adam for epochs; mean loss per epoch.

    weights: class weights of the cross-entropy; loss_fn: replaces it (e.g. distillation);
    seed: set before the optimiser (initial weights: call set_seed before building the model).
    """
    if seed is not None:
        set_seed(seed)
    device = device or torch.device("cpu")
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    if loss_fn is None:
        loss_fn = nn.CrossEntropyLoss(weight=None if weights is None else weights.to(device))
    history = []
    for ep in range(epochs):
        history.append(train_epoch(model, loader, opt, loss_fn, device))
        if verbose:
            print(f"  epoca {ep + 1}/{epochs}  loss {history[-1]:.4f}")
    return history


def first_batch_hash(loader) -> str:
    """First 16 hex digits of the SHA-1 of the first batch ("" if empty): same hash, same first batch."""
    import hashlib
    for x, y in loader:
        h = hashlib.sha1()
        h.update(np.ascontiguousarray(x.detach().cpu().numpy()).tobytes())
        h.update(np.ascontiguousarray(y.detach().cpu().numpy()).tobytes())
        return h.hexdigest()[:16]
    return ""
