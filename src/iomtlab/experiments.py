"""Lab 3 tools: run one experiment per line, keep a log, test once.

Call setup(...) once with the table and the three groups of people, then:

    run(name, model="forest", features="all", split="subject", **parameters)
    show_log(), plot_log(), confusion(model, name)
    final_test(name)   # once, on the test people
    test_report()
    show_window_features(who, k)
    reset()            # empty the log and start again

Every run trains on the training people, scores on the validation people
(macro-F1), measures the cost of the model on a node (16 B per node,
Tabanelli et al., 2022) and writes one row in `log`.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, confusion_matrix

from iomtlab.spec import active


def class_names():
    """The class names of the active dataset (spec.use): the TUG phases unless a project changed it."""
    return list(active().classes)

try:
    from IPython.display import display
except ImportError:                      # outside a notebook: print instead
    display = print

__all__ = ["setup", "reset", "log", "run", "show_log", "plot_log", "confusion", "final_test", "test_report", "show_window_features"]

# the data of the lab, filled by setup()
D = {}
# one row per experiment (the same object for the whole session: never reassigned)
log = pd.DataFrame(columns=["model", "features", "n features", "F1 training", "F1 validation", "gap",
                            "worst class", "nodes", "KiB", "comparisons"])
SETTINGS = {}        # name of a row → (model, features, parameters, split), to retrain it in final_test
FINAL = {}           # filled by final_test: the test is used once

FAMILY = {"mean": "amplitude", "min": "amplitude", "max": "amplitude", "rms": "amplitude", "corr": "cross_axis", "sma": "norm",
          "std": "dispersion", "iqr": "dispersion", "jerk": "dynamics", "zcr": "dynamics", "fdom": "spectral", "sent": "spectral",
          "b0": "spectral", "b2": "spectral", "b5": "spectral", "b10": "spectral"}       # bands of features.BANDS


def setup(X, y, subject, feature_names, in_train, in_val, in_test):
    """Store the table (one row per window) and the three boolean masks of people."""
    D.update(X=X, y=y, subject=subject, names=list(feature_names), train=in_train, val=in_val, test=in_test)


def reset():
    """Start again: empty the log and forget the settings and the final test (the data stay as given to setup)."""
    log.drop(log.index, inplace=True)          # same object, emptied: the notebook's log stays linked
    SETTINGS.clear()
    FINAL.clear()
    print("log emptied: you can start again")


def family_of(name):
    # mean_ay → amplitude, jerk_gx → dynamics, mean_anorm → norm, b20_450_emg1 → spectral;
    # a prefix the course does not know (a feature added by a project) → "other"
    if name.endswith("norm"):
        return "norm"
    prefix = name.split("_")[0]
    if prefix in FAMILY:
        return FAMILY[prefix]
    return "spectral" if re.fullmatch(r"b[0-9.]+", prefix) else "other"


def sensor_of(name):
    # the channel after the last "_": a… = accelerometer, g…/w… = gyroscope
    return "accelerometer" if name.rsplit("_", 1)[1] in ("ax", "ay", "az", "anorm") else "gyroscope"


def columns(features):
    """1 The columns of X to use: "all", families, sensors or feature names."""
    if isinstance(features, str):
        features = [features]
    if features == ["all"]:
        return list(range(len(D["names"])))
    chosen = [i for i, n in enumerate(D["names"]) if n in features or family_of(n) in features or sensor_of(n) in features]
    assert chosen, f"no feature matches {features}"
    return chosen


def split_rows(split):
    """2 Training and validation rows: by subject (default) or windows mixed at random."""
    if split == "random":
        pool = np.where(~D["test"])[0]
        tr, va = train_test_split(pool, test_size=D["val"].sum() / len(pool), random_state=0)
        n = len(D["y"])
        return np.isin(np.arange(n), tr), np.isin(np.arange(n), va)
    return D["train"], D["val"]


def build(model, parameters):
    """3 An unfitted scikit-learn model: a tree, or a forest of 50 trees by default."""
    if model == "tree":
        return DecisionTreeClassifier(random_state=0, **parameters)
    return RandomForestClassifier(**{"n_estimators": 50, "random_state": 0, "n_jobs": -1, **parameters})


def cost(m, cols, rows):
    """7 Cost on a node: nodes, KiB (16 B per node), comparisons per window (questions on one path, all trees)."""
    trees = m.estimators_ if hasattr(m, "estimators_") else [m]
    nodes = sum(t.tree_.node_count for t in trees)
    comparisons = sum(t.decision_path(D["X"][rows][:, cols]).sum(axis=1).mean() - 1 for t in trees)
    return nodes, nodes * 16 / 1024, float(comparisons)


def run(name, model="forest", features="all", split="subject", **parameters):
    """One experiment: 1 columns 2 split 3 build 4 fit 5 predict 6 macro-F1 7 cost 8 a row in the log."""
    X, y = D["X"], D["y"]
    if name in log.index:
        print(f"note: «{name}» was already in the log; its row is replaced")
    cols = columns(features)                                                     # 1
    train_rows, val_rows = split_rows(split)                                     # 2
    m = build(model, parameters).fit(X[train_rows][:, cols], y[train_rows])      # 3 4
    f1_train = f1_score(y[train_rows], m.predict(X[train_rows][:, cols]), average="macro")
    per_class = f1_score(y[val_rows], m.predict(X[val_rows][:, cols]), average=None,   # 5 6
                         labels=list(range(len(class_names()))), zero_division=0)
    nodes, kib, comparisons = cost(m, cols, val_rows)                            # 7
    log.loc[name] = [model, features if isinstance(features, str) else "+".join(features), len(cols), f1_train,   # 8
                     per_class.mean(), f1_train - per_class.mean(), class_names()[int(per_class.argmin())], nodes, kib, comparisons]
    SETTINGS[name] = (model, features, parameters, split)
    print(f"{name}: macro-F1 training {f1_train:.3f} · validation {per_class.mean():.3f} · {kib:.1f} KiB")
    return m


def show_log():
    """The log, best validation macro-F1 first."""
    display(log.sort_values("F1 validation", ascending=False).round(3))


def plot_log(limit_kib=64):
    """Validation macro-F1 against memory, one dot per experiment, with the node limit."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(log["KiB"].astype(float), log["F1 validation"].astype(float), color="tab:blue", zorder=3)
    for name, row in log.iterrows():
        ax.annotate(name, (float(row["KiB"]), float(row["F1 validation"])), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.axvline(limit_kib, color="tab:red", linestyle="--", label=f"node limit: {limit_kib} KiB")
    ax.set_xscale("log")
    ax.set(xlabel="memory of the model, KiB (log scale)", ylabel="macro-F1 on the validation people",
           title="every dot is one experiment: higher is better, further left is cheaper")
    ax.grid(alpha=0.4, which="both"); ax.legend(); plt.show()


def confusion(m, name):
    """Confusion matrix of a model on the validation people, each row divided by its total."""
    cols = columns(SETTINGS[name][1])
    matrix = confusion_matrix(D["y"][D["val"]], m.predict(D["X"][D["val"]][:, cols]),
                              labels=list(range(len(class_names()))), normalize="true")
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    for r in range(len(class_names())):
        for c in range(len(class_names())):
            ax.text(c, r, f"{matrix[r, c]:.2f}", ha="center", va="center", color="white" if matrix[r, c] > 0.5 else "black")
    ax.set_xticks(range(len(class_names())), class_names(), rotation=30); ax.set_yticks(range(len(class_names())), class_names())
    ax.set(xlabel="predicted phase", ylabel="true phase", title=f"{name}: validation people, share of each row")
    plt.show()


def final_test(name):
    """Part 5, once: retrain the settings of a row on training + validation, score the test people."""
    assert not FINAL, "the test set is used once: final_test was already called"
    model, features, parameters, split = SETTINGS[name]
    assert split == "subject", f"{name} was scored with a random split: choose a row split by subject"
    X, y, cols = D["X"], D["y"], columns(features)
    rows = D["train"] | D["val"]
    m = build(model, parameters).fit(X[rows][:, cols], y[rows])
    FINAL["predicted"] = m.predict(X[D["test"]][:, cols])
    FINAL[name] = f1_score(y[D["test"]], FINAL["predicted"], average="macro")
    print(f"{name}: macro-F1 validation {log.loc[name, 'F1 validation']:.3f} → test {FINAL[name]:.3f} (people never used before)")
    return m


def test_report():
    """After final_test: confusion matrix (counts) and recall, precision, F1 per phase on the test people."""
    true, predicted = D["y"][D["test"]], FINAL["predicted"]
    matrix = confusion_matrix(true, predicted, labels=list(range(len(class_names()))))
    display(pd.DataFrame(matrix, index=[f"true {n}" for n in class_names()], columns=[f"pred. {n}" for n in class_names()]))
    recall = np.diag(matrix) / np.maximum(matrix.sum(axis=1), 1)
    precision = np.diag(matrix) / np.maximum(matrix.sum(axis=0), 1)
    f1 = np.where(recall + precision > 0, 2 * recall * precision / np.maximum(recall + precision, 1e-12), 0)
    display(pd.DataFrame({"windows": matrix.sum(axis=1), "recall": recall, "precision": precision, "F1": f1}, index=class_names()).round(2))
    print(f"accuracy {np.trace(matrix) / matrix.sum():.3f} · macro-F1 = mean of the F1 column = {f1.mean():.3f}")


def show_window_features(who, k):
    """One window of subject `who` (its k-th in the table): the 48 channel features as a grid, plus the 4 norms."""
    rows = np.where(D["subject"] == who)[0]
    assert len(rows), f"no windows for {who}"
    row = rows[k]
    part = "test" if D["test"][row] else ("validation" if D["val"][row] else "training")
    stats, channels = ["mean", "min", "max", "rms", "std", "iqr", "jerk", "zcr"], ["ax", "ay", "az", "gx", "gy", "gz"]
    value = dict(zip(D["names"], D["X"][row]))
    grid = pd.DataFrame([[value.get(f"{s}_{c}", np.nan) for c in channels] for s in stats], index=stats, columns=channels)
    print(f"{who}, window {k} ({part} people) · true phase: {class_names()[D['y'][row]]}")
    display(grid.round(2))
    print("norms:", {n: round(float(v), 2) for n, v in value.items() if n.endswith("norm")})
