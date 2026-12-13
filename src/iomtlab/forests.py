"""Forests (Lab 3): cross-validated predictions and cost on a node.

On a microcontroller a forest is stored as arrays (feature, threshold, left, right): 16 B per node
(Tabanelli, Tagliavini and Benini, IEEE TCAD 41(11), 2022, Table V). A decision walks one path per tree.
Folds are (train_mask, test_mask) pairs, as iomtlab.evaluation yields them.
"""
from __future__ import annotations

import math

import numpy as np

from iomtlab.config import N_CLASSES, WINDOW_SIZE
from iomtlab.evaluation import macro_f1

__all__ = ["BYTES_PER_NODE", "cross_predict", "forest_cost", "features_cost",
           "mdi_orders", "evaluate_forest"]

#: Tabanelli et al., 2022.
BYTES_PER_NODE = 16


def cross_predict(make_model, X, y, folds):
    """(pred (n,), macro-F1 per fold): a new make_model() per fold; every row predicted once."""
    X = np.asarray(X)
    y = np.asarray(y, dtype=np.int64)
    pred = np.full(len(y), -1, dtype=np.int64)
    scores = []
    for tr, te in folds:
        m = make_model().fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
        scores.append(macro_f1(y[te], pred[te]))
    if (pred < 0).any():
        raise ValueError(f"{int((pred < 0).sum())} righe mai in prova: le pieghe non coprono i dati")
    return pred, np.array(scores)


def forest_cost(forest, X=None) -> dict:
    """Dict: trees, nodes (leaves included), leaves, max_depth, bytes; with X, mean comparisons per decision."""
    trees = [e.tree_ for e in forest.estimators_]
    nodes = int(sum(t.node_count for t in trees))
    leaves = int(sum(t.n_leaves for t in trees))
    out = {"trees": len(trees), "nodes": nodes, "leaves": leaves,
           "max_depth": int(max(t.max_depth for t in trees)),
           "bytes": nodes * BYTES_PER_NODE}
    if X is not None:
        path, _ = forest.decision_path(np.asarray(X, dtype=np.float32))
        visited = np.asarray(path.sum(1)).ravel()
        out["mean_comparisons"] = float((visited - len(trees)).mean())   # leaves do not compare
    return out


def _ops_per_feature(T: int) -> dict:
    """Operations of one feature on T samples (block 1.1): +, ×, comparison, MAC count 1; a sort n log2 n."""
    return {
        "mean": T + 1,
        "min": T, "max": T,
        "rms": 2 * T + 2,
        "std": 3 * T + 2,
        "iqr": int(T * math.log2(T)),         # sort
        "jerk": 3 * (T - 1) + 1,
        "zcr": 2 * T + 1 + T + (T - 1) + (T - 1),
    }


def features_cost(names, T: int | None = None) -> int:
    """Operations per window of the features names on T samples; each norm (5 per sample) counted once."""
    if T is None:
        from iomtlab.spec import active
        T = active().window
    per = _ops_per_feature(T)
    total, norms = 0, set()
    for n in names:
        prefix = n.split("_")[0]
        if n.endswith("norm"):
            sensor = n.split("_")[1][0]
            if sensor not in norms:
                norms.add(sensor)
                total += 5 * T                # the norm
            total += per[prefix]
            continue
        if prefix not in per:
            raise ValueError(f"feature sconosciuta: {n}")
        total += per[prefix]
    return int(total)


def _forest(n_trees, max_depth, seed):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=n_trees, max_depth=max_depth,
                                  random_state=seed, n_jobs=2)


def mdi_orders(X, y, folds, n_trees: int = 50, seed: int = 0) -> list:
    """Per fold, feature indices by impurity importance (MDI) on the training part, most important first."""
    X = np.asarray(X)
    y = np.asarray(y, dtype=np.int64)
    out = []
    for tr, _ in folds:
        rf = _forest(n_trees, None, seed).fit(X[tr], y[tr])
        out.append(np.argsort(rf.feature_importances_)[::-1])
    return out


def evaluate_forest(X, y, names, folds, n_trees: int, max_depth=None, k=None,
                    orders=None, seed: int = 0) -> dict:
    """One forest configuration on every fold (a list): macro-F1, std and mean cost on the node.

    k: the k most important features of each fold (orders from mdi_orders; None: all).
    """
    X = np.asarray(X)
    y = np.asarray(y, dtype=np.int64)
    folds = list(folds)
    if k is not None and orders is None:
        orders = mdi_orders(X, y, folds, seed=seed)
    f1, cost, ops = [], [], []
    for i, (tr, te) in enumerate(folds):
        cols = np.arange(X.shape[1]) if k is None else np.sort(orders[i][:k])
        rf = _forest(n_trees, max_depth, seed).fit(X[tr][:, cols], y[tr])
        f1.append(macro_f1(y[te], rf.predict(X[te][:, cols])))
        cost.append(forest_cost(rf, X[te][:, cols]))
        ops.append(features_cost([names[c] for c in cols]))
    return {"n_trees": n_trees, "max_depth": max_depth, "k": len(names) if k is None else k,
            "macro_f1": float(np.mean(f1)), "f1_std": float(np.std(f1)),
            "nodes": float(np.mean([c["nodes"] for c in cost])),
            "bytes": float(np.mean([c["bytes"] for c in cost])),
            "mean_comparisons": float(np.mean([c["mean_comparisons"] for c in cost])),
            "feature_ops": float(np.mean(ops))}
