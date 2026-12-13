"""Splits (boolean (train_mask, test_mask) pairs from the group of each row), metrics, tables."""
from __future__ import annotations

import numpy as np

from iomtlab.config import LABEL_NAMES, N_CLASSES

__all__ = [
    "loso_folds", "incremental_loso_subsets",
    "subject_folds", "kfold_shuffled",
    "macro_f1", "confusion_report", "top_k_table", "accuracy_with_exit",
    "per_subject_scores",
]


# ══════════════════════════════════════════════════════════ splits
def loso_folds(groups):
    """Leave-one-subject-out: one fold per subject, sorted (as in the source study, Matey-Sanz et al.)."""
    groups = np.asarray(groups, dtype=object).astype(str)
    for s in np.unique(groups):
        test = groups == s
        yield ~test, test


def subject_folds(groups, k: int = 5, seed: int = 0):
    """k folds of subjects (shuffled with seed), each subject tested once; sizes not balanced."""
    groups = np.asarray(groups, dtype=object).astype(str)
    subs = np.unique(groups)
    if k > len(subs):
        raise ValueError(f"{k} pieghe per {len(subs)} soggetti: impossibile")
    rng = np.random.default_rng(seed)
    order = subs.copy()
    rng.shuffle(order)                       # subjects, not rows
    for part in np.array_split(order, k):
        test = np.isin(groups, part)
        yield ~test, test


def incremental_loso_subsets(groups, test_subject, sizes=None, repeats: int = 3,
                             seed: int = 0):
    """Incremental LOSO: test_subject held out, n random other subjects in training, repeats times per n.
    Yields (n, repetition, train_mask, test_mask)."""
    groups = np.asarray(groups, dtype=object).astype(str)
    test_subject = str(test_subject)
    others = [s for s in np.unique(groups) if s != test_subject]
    if not others:
        raise ValueError(f"{test_subject} non compare in groups, oppure è il "
                         f"solo soggetto presente")
    sizes = sizes if sizes is not None else [1, 2, 4, 8, len(others)]
    sizes = [n for n in sizes if 1 <= n <= len(others)]
    test = groups == test_subject
    rng = np.random.default_rng(seed)
    for n in sizes:
        r = 1 if n == len(others) else repeats   # one draw with all subjects
        for i in range(r):
            train_subjects = rng.choice(others, size=n, replace=False)
            yield n, i, np.isin(groups, train_subjects), test


def kfold_shuffled(n: int, k: int = 5, seed: int = 0):
    """Random k-fold over rows, ignoring subjects (optimistic: for comparison only)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    for part in np.array_split(idx, k):
        test = np.zeros(n, dtype=bool)
        test[part] = True
        yield ~test, test


# ══════════════════════════════════════════════════════════ metrics
def macro_f1(y_true, y_pred, K: int | None = None) -> float:
    """Mean F1 over all K classes; an absent class counts 0 (sklearn labels=range(K), zero_division=0)."""
    if K is None:
        from iomtlab.spec import active
        K = active().n_classes
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    C = np.zeros((K, K), dtype=np.int64)
    np.add.at(C, (y_true, y_pred), 1)        # rows true, columns predicted
    tp = np.diag(C).astype(np.float64)
    prec = tp / np.maximum(C.sum(0), 1)
    rec = tp / np.maximum(C.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return float(f1.mean())


def confusion_report(y_true, y_pred, names=None, normalize: str | None = None):
    """Confusion matrix (normalize None, "row" or "col") and per-class precision, recall, F1."""
    if names is None:
        from iomtlab.spec import active
        names = active().classes
    names = list(names)
    K = len(names)
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    C = np.zeros((K, K), dtype=np.int64)
    np.add.at(C, (y_true, y_pred), 1)
    M = C.astype(np.float64)
    if normalize == "row":
        M = M / np.maximum(C.sum(1, keepdims=True), 1)
    elif normalize == "col":
        M = M / np.maximum(C.sum(0, keepdims=True), 1)
    elif normalize is not None:
        raise ValueError("normalize deve essere None, 'row' o 'col'")
    tp = np.diag(C).astype(np.float64)
    prec = tp / np.maximum(C.sum(0), 1)
    rec = tp / np.maximum(C.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return {"matrix": C, "normalized": M, "names": names,
            "precision": prec, "recall": rec, "f1": f1,
            "macro_f1": float(f1.mean()),
            "accuracy": float(tp.sum() / max(C.sum(), 1)),
            "normalize": normalize}


def top_k_table(importance, names, k: int = 5):
    """The k most important features as [index, name, importance], largest first."""
    importance = np.asarray(importance, dtype=np.float64)
    order = np.argsort(importance)[::-1][:k]
    return [[int(i), str(names[i]), float(importance[i])] for i in order]


# ══════════════════════════════════════════════════════════ early exit
def accuracy_with_exit(z_exit, z_full, take_exit, y) -> float:
    """Accuracy when the exit decides where take_exit is True and the full model elsewhere."""
    z_exit = np.asarray(z_exit)
    z_full = np.asarray(z_full)
    take = np.asarray(take_exit, dtype=bool)
    y = np.asarray(y, dtype=np.int64)
    pred = np.where(take, z_exit.argmax(1), z_full.argmax(1))
    return float((pred == y).mean())


def per_subject_scores(groups, y_true, y_pred, metric=None) -> "pd.DataFrame":
    """metric (default macro_f1) per subject: DataFrame subject, n, score."""
    import pandas as pd
    metric = metric or macro_f1
    groups = np.asarray(groups, dtype=object).astype(str)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rows = []
    for s in np.unique(groups):
        m = groups == s
        rows.append({"subject": s, "n": int(m.sum()),
                     "score": float(metric(y_true[m], y_pred[m]))})
    return pd.DataFrame(rows)
