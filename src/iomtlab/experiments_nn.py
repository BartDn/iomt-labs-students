"""Lab 4 tools: the same scheme as Lab 3 (iomtlab.experiments), for networks and forests.

Call setup(...) once with the windows and the three groups of people, then:

    run(name, model="cnn", **arguments)   # one experiment, one row in the log
    show_log(), plot_log(limit_kib=64), curves(*names), confusion(model, name)
    final_test(name, against=None)        # once, on the test people
    test_report(), scores_on_test(windows)
    reset()                               # empty the log and start again

run(...) follows the 8 steps of Lab 3: 1 input 2 split 3 build 4 fit 5 predict 6 macro-F1
7 cost 8 a row in the log. Only 3 and 7 depend on the model:
  model = "cnn" (ExampleCNN: width, kernel, hidden), "lstm" (LSTMNet: hidden, layers),
          "cnn+lstm" (DeepConvLSTM: n_filters, n_blocks, kernel_size, hidden, n_lstm),
          a class of your own (an nn.Module), or "forest" / "tree" (scikit-learn, as in Lab 3,
          on the features of Lab 2 (52 for TUG): max_depth, n_estimators, min_samples_leaf, class_weight).
Networks: Adam, cross-entropy weighted by inverse class frequency (class_weights), epochs,
lr, batch, seed; input scaled by "full scale" (train.to_input), "standard" (mean and std
of each channel on the training people) or a scaling added with register_scaling, optionally augmented (augment, training batches only).
final_test retrains a row on training + validation people (folds 1-4: for "cnn" with the
defaults this is train.fit_reference) and scores the test people (fold 0) once.
"""
from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from iomtlab.spec import active
from iomtlab.models import ExampleCNN, DeepConvLSTM, layer_profile, count_parameters
from iomtlab.models.memory import peak_activation_bytes
from iomtlab.models.recurrent import LSTMNet
from iomtlab.train import inverse_freq_weights, make_loader, set_seed, to_input

try:
    from IPython.display import display
except ImportError:                      # outside a notebook: print instead
    display = print

__all__ = ["setup", "reset", "log", "LIMITS", "MODELS", "AUGMENT", "run", "show_log", "plot_log", "curves",
           "confusion", "final_test", "test_report", "scores_on_test", "fits", "register_augment", "grid",
           "test_by_group", "register_scaling", "SCALINGS"]

#: The networks of Parts 2, 3 and 4: name -> constructor. "forest" and "tree" are scikit-learn (step 3).
MODELS = {"cnn": ExampleCNN, "lstm": LSTMNet, "cnn+lstm": DeepConvLSTM}
#: Augmentations of the training batches (never of validation or test), all label-preserving.
AUGMENT = ("rotate", "scale", "jitter")
#: Augmentations added by a project with register_augment: name -> function of a batch (B, C, T) at full scale.
EXTRA_AUGMENT = {}
def _standard(x_train):
    """The built-in scaling: mean and standard deviation of each channel over the training windows."""
    mean, std = x_train.mean(dim=(0, 2), keepdim=True), x_train.std(dim=(0, 2), keepdim=True)
    return lambda x: (x - mean) / std


#: Input scalings applied after the division by the full scale: name -> fit(x_train) returning transform(x).
#: "standard" is built in; a project adds its own with register_scaling.
SCALINGS = {"standard": _standard}
#: The node of Part 5. Assumption, not a datasheet: 64 KiB for the model (as in Lab 3), 10 KiB of RAM
#: (class 1 of RFC 7228), 1 M MACs per window.
LIMITS = {"KiB": 64, "RAM KiB": 10, "MACs": 1_000_000}


def class_names():
    """The class names of the active dataset (spec.use): the TUG phases unless a project changed it."""
    return list(active().classes)


def n_classes():
    return active().n_classes


TREES = (RandomForestClassifier, DecisionTreeClassifier)

D = {}               # the data of the lab, filled by setup()
# one row per experiment (the same object for the whole session: never reassigned)
log = pd.DataFrame(columns=["model", "input", "F1 training", "F1 validation", "gap", "worst class", "KiB",
                            "parameters", "MACs", "RAM KiB", "nodes", "comparisons", "best epoch", "seconds"])
SETTINGS = {}        # name of a row -> (model, arguments, parameters), to retrain it in final_test
CURVES = {}          # name of a row -> loss and validation macro-F1 of every epoch (networks only)
FINAL = {}           # filled by final_test: the test is used once


def _scale_all(x, rows):
    """Every scaling fitted on the windows rows only: (inputs by name, transforms by name, mean, std)."""
    T = {n: fit(x[rows]) for n, fit in SCALINGS.items()}
    mean, std = x[rows].mean(dim=(0, 2), keepdim=True), x[rows].std(dim=(0, 2), keepdim=True)
    return {"full scale": x, **{n: t(x) for n, t in T.items()}}, T, mean, std


def setup(W, in_train, in_val, in_test, device=None):
    """Store the windows (as network input), the phases, the subjects and the three masks of people.

    The input of a network is X divided by the full scale (train.to_input), then one of the scalings of SCALINGS,
    fitted on the training windows only: D["inputs"][name] for every name, D["transform"][name] to apply the same
    scaling to an augmented batch.
    """
    x = to_input(W["X"], device)
    tr = np.asarray(in_train)
    inputs, T, mean, std = _scale_all(x, tr)
    D.clear()
    D.update(x=x, inputs=inputs, transform=T, mean=mean, std=std,
             y=np.asarray(W["y"]), subject=np.asarray(W["subject"]), X_raw=W["X"],
             train=tr, val=np.asarray(in_val), test=np.asarray(in_test))


def register_scaling(name, fit):
    """Add an input scaling: fit takes the training windows (N, C, T), already divided by the full scale, and
    returns a function transform(x) that maps windows (N, C, T) to windows of the same shape.

    The statistics come from the training windows only, because fit sees nothing else. After
    register_scaling("minmax", fit), run(..., scaling="minmax") trains and scores on that input; with augment,
    transform is applied to every augmented batch. Whatever transform does, the node must do too: write it in
    the report. Registered before or after setup.
    """
    if name in ("full scale", "standard"):
        raise ValueError(f"{name!r} is a built-in scaling")
    SCALINGS[name] = fit
    if "x" in D:                                     # setup already called: fit it now on the training windows
        t = fit(D["x"][D["train"]])
        D["transform"][name], D["inputs"][name] = t, t(D["x"])


def reset():
    """Start again: empty the log and forget the settings and the final test (the data stay)."""
    log.drop(log.index, inplace=True)          # same object, emptied: the notebook's log stays linked
    for d in (SETTINGS, CURVES, FINAL):
        d.clear()
    print("log emptied: you can start again")


def augment_batch(xb, kinds):
    """Transform a batch of full-scale windows (B, C, T): a new random draw at every batch.

    rotate: a 180° turn of the device about x, y or z, or none (one of four, per window): in every
            triad of the active dataset (spec.triads: for TUG the accelerometer and the gyroscope)
            the other two axes change sign, the same turn for all the triads of a window.
    scale:  every window multiplied by 1 + 0.1·N(0, 1).
    jitter: + 0.005·N(0, 1) per sample (for TUG 0.39 m/s², 5 °/s at full scale).
    """
    B = xb.shape[0]
    if "rotate" in kinds:
        triads = active().triads
        if not triads:
            raise ValueError("rotate turns the triads of a vector sensor: this dataset has none (spec.triads)")
        axis = torch.randint(0, 4, (B,))                             # 0 none, 1 x, 2 y, 3 z
        sign = torch.ones(B, 3)
        for a in (1, 2, 3):
            sign[axis == a] = -1.0
            sign[axis == a, a - 1] = 1.0                             # the axis of the turn keeps its sign
        full = torch.ones(B, xb.shape[1])
        for t in triads:
            full[:, list(t)] = sign                                  # the same turn for every triad
        xb = xb * full[:, :, None]
    if "scale" in kinds:
        xb = xb * (1 + 0.1 * torch.randn(B, 1, 1))
    if "jitter" in kinds:
        xb = xb + 0.005 * torch.randn_like(xb)
    for k in kinds:                                                  # the ones registered by a project, in order
        if k in EXTRA_AUGMENT:
            xb = EXTRA_AUGMENT[k](xb)
    return xb


def register_augment(name, fn):
    """Add an augmentation: fn takes a training batch (B, C, T) at full scale and returns one of the same shape.

    After register_augment("shift", my_shift), run(..., augment=("rotate", "shift")) applies both, at every batch,
    to the training people only. It must not change the class of a window.
    """
    if name in AUGMENT:
        raise ValueError(f"{name!r} is a built-in augmentation")
    EXTRA_AUGMENT[name] = fn


def is_tree(model):
    return isinstance(model, str) and model in ("forest", "tree")


def features():
    """The features of Lab 2 (features.extract; 52 for TUG), computed once from the same windows."""
    if "F" not in D:
        from iomtlab.features import extract
        D["F"], _ = extract(D["X_raw"], blocks=("amplitude", "dispersion", "dynamics", "norm"))
    return D["F"]


def build(model, parameters, seed):
    """3 The model with its initial weights: a network (after the seed), or a scikit-learn tree or forest."""
    if model == "tree":
        return DecisionTreeClassifier(random_state=0, **parameters)
    if model == "forest":
        return RandomForestClassifier(**{"n_estimators": 50, "random_state": 0, "n_jobs": -1, **parameters})
    if isinstance(model, str) and model not in MODELS:
        raise ValueError(f"model is one of {list(MODELS) + ['forest', 'tree']} or a class of yours, not {model!r}")
    set_seed(seed)                                                   # the seed, before the network
    return (MODELS[model] if isinstance(model, str) else model)(**parameters)


def fit(m, rows, a, watch=None):
    """4 Train m on rows; a = the arguments of the row. Networks: the loop of Part 1.2, returns the curves."""
    if isinstance(m, TREES):
        m.fit(features()[rows], D["y"][rows])
        return [], []
    augment = a["augment"]
    x = D["inputs"]["full scale"] if augment else D["inputs"][a["scaling"]]   # augment first, then scale
    loader = make_loader(x[rows], D["y"][rows], batch=a["batch"], seed=a["seed"])   # shuffled batches
    w = inverse_freq_weights(D["y"][rows]) if a["class_weights"] else None
    loss_fn = nn.CrossEntropyLoss(weight=w)                          # the loss
    opt = torch.optim.Adam(m.parameters(), lr=a["lr"])               # the optimiser
    losses, f1s = [], []
    for epoch in range(a["epochs"]):                                 # the epochs
        m.train()
        total = 0.0
        for xb, yb in loader:
            if augment:                                              # a new transformation at every batch
                xb = augment_batch(xb, augment)
                if a["scaling"] != "full scale":
                    xb = D["transform"][a["scaling"]](xb)
            opt.zero_grad()                                          # forget the last gradient
            loss = loss_fn(m(xb), yb)                                # forward and loss
            loss.backward()                                          # backward: the gradients
            opt.step()                                               # update the weights
            total += loss.item()
        losses.append(total / len(loader))
        if watch is not None:
            f1s.append(macro_f1(m, watch, a).mean())                 # validation macro-F1 after this epoch
    return losses, f1s


#: Windows per forward pass when scoring: a large network (a teacher at the size of its paper) on every window at
#: once would need its activations for all of them in memory.
EVAL_BATCH = 1024


def logits_in_batches(m, x, batch=None):
    """The logits of m on the tensor x (N, C, T), EVAL_BATCH windows at a time, without gradients."""
    batch = batch or EVAL_BATCH
    with torch.no_grad():
        return torch.cat([m(x[i:i + batch]) for i in range(0, len(x), batch)])


def scores(m, rows, a):
    """5 The five scores of every window in rows: softmax of the logits, or predict_proba of the forest."""
    if isinstance(m, TREES):
        return m.predict_proba(features()[rows])
    m.eval()                                                         # evaluation mode, no gradients
    return torch.softmax(logits_in_batches(m, D["inputs"][a["scaling"]][rows]), dim=1).numpy()


def macro_f1(m, rows, a):
    """5 6 The phase with the highest score; F1 of each phase (0 if absent)."""
    return f1_score(D["y"][rows], scores(m, rows, a).argmax(1), labels=list(range(n_classes())), average=None, zero_division=0)


def cost(m, rows):
    """7 Cost on a node: KiB of the model, then parameters, MACs, RAM (networks) or nodes, comparisons (trees)."""
    if isinstance(m, TREES):
        trees = m.estimators_ if hasattr(m, "estimators_") else [m]
        nodes = sum(t.tree_.node_count for t in trees)
        comparisons = sum(t.decision_path(features()[rows]).sum(axis=1).mean() - 1 for t in trees)
        return nodes * 16 / 1024, np.nan, np.nan, np.nan, nodes, float(comparisons)   # 16 B per node, as Lab 3
    params = count_parameters(m)
    return params * 4 / 1024, params, layer_profile(m).macs, peak_activation_bytes(m) / 1024, np.nan, np.nan


def run(name, model="cnn", epochs=15, lr=1e-3, batch=64, class_weights=True, seed=0, scaling="full scale",
        augment=(), **parameters):
    """One experiment: 1 input 2 split 3 build 4 fit 5 predict 6 macro-F1 7 cost 8 a row in the log."""
    augment = (augment,) if isinstance(augment, str) else tuple(augment or ())
    if [g for g in augment if g not in AUGMENT and g not in EXTRA_AUGMENT] or scaling not in D.get("inputs", {}):
        raise ValueError(f"augment takes {AUGMENT + tuple(EXTRA_AUGMENT)}; scaling takes {list(D.get('inputs', {}))} "
                         f"(call setup first; add one with register_scaling)")
    if name in log.index:
        print(f"note: «{name}» was already in the log; its row is replaced")
    a = dict(epochs=epochs, lr=lr, batch=batch, class_weights=class_weights, seed=seed, scaling=scaling, augment=augment)
    t0 = time.perf_counter()
    source = f"{features().shape[1]} features" if is_tree(model) else scaling + "".join(" + " + g for g in augment)   # 1
    train_rows, val_rows = D["train"], D["val"]                                                 # 2
    m = build(model, parameters, seed)                                                          # 3
    losses, f1s = fit(m, train_rows, a, watch=None if is_tree(model) else val_rows)            # 4
    f1_train = macro_f1(m, train_rows, a).mean()                                                # 5 6
    per_class = macro_f1(m, val_rows, a)
    kib, params, macs, ram, nodes, comparisons = cost(m, val_rows)                              # 7
    seconds = time.perf_counter() - t0
    family = model if isinstance(model, str) else model.__name__
    log.loc[name] = [family, source, f1_train, per_class.mean(), f1_train - per_class.mean(),     # 8
                     class_names()[int(per_class.argmin())], kib, params, macs, ram, nodes, comparisons,
                     int(np.argmax(f1s)) + 1 if f1s else np.nan, seconds]
    SETTINGS[name] = (model, a, parameters)
    if f1s:
        CURVES[name] = {"loss": losses, "F1 validation": f1s}
    print(f"{name}: macro-F1 training {f1_train:.3f} · validation {per_class.mean():.3f} · {kib:.1f} KiB · {seconds:.0f} s")
    return m


def grid(prefix, space, **fixed):
    """Grid search: one run for every combination of the values in space, all scored on the validation people.

    space: {argument of run: list of values}; model can be one of them (a list of classes or names).
    fixed: arguments common to every run. Each row is named "prefix: k=v, ...". Returns the rows of this grid
    that fit the node (LIMITS), best validation macro-F1 first.
    """
    keys = list(space)
    names = []
    for values in itertools.product(*(space[k] for k in keys)):
        args = dict(zip(keys, values))
        label = ", ".join(f"{k}={getattr(v, '__name__', v)}" for k, v in args.items())
        name = f"{prefix}: {label}"
        run(name, **fixed, **args)
        names.append(name)
    rows = log.loc[names]
    rows = rows[rows.apply(fits, axis=1)]
    return rows.sort_values("F1 validation", ascending=False)


def test_by_group(name, folds):
    """Leave-one-group-out estimate of the settings of a row: each group of people is the test once.

    For every group g of folds: train the settings of `name` on all the other groups, score g. Returns one row
    per group (people, windows, macro-F1) and prints mean and standard deviation. With one person per group it is
    leave-one-subject-out (LOSO). It does not touch the log, the masks of setup or FINAL.
    """
    model, a, parameters = SETTINGS[name]
    subject = D["subject"].astype(str)
    saved = {k: D[k] for k in ("train", "val", "test", "inputs", "transform", "mean", "std")}
    rows = []
    try:
        for i, people in enumerate(folds):
            out = np.isin(subject, people)
            x = D["x"]
            inputs, T, mean, std = _scale_all(x, ~out)                  # every scaling fitted without g
            D.update(inputs=inputs, transform=T, mean=mean, std=std)
            m = build(model, parameters, a["seed"])
            fit(m, ~out, a)
            f1 = f1_score(D["y"][out], scores(m, out, a).argmax(1), average="macro",
                          labels=list(range(n_classes())), zero_division=0)
            rows.append({"group": i + 1, "people": " ".join(people), "windows": int(out.sum()), "macro-F1": f1})
    finally:
        D.update(saved)
    table = pd.DataFrame(rows).set_index("group")
    print(f"{name}, leave one group out ({len(folds)} groups): macro-F1 {table['macro-F1'].mean():.3f} "
          f"± {table['macro-F1'].std(ddof=1):.3f} (mean ± standard deviation over the groups)")
    return table


def fits(row, limits=None):
    """True if a row of the log is within the limits (a cost the model does not have is not checked)."""
    L = limits or LIMITS
    ok = lambda v, lim: pd.isna(v) or float(v) <= lim
    return ok(row["KiB"], L["KiB"]) and ok(row["RAM KiB"], L["RAM KiB"]) and ok(row["MACs"], L["MACs"])


def show_log(model=None):
    """The log, best validation macro-F1 first, with «fits the node» (LIMITS); model: one family only."""
    shown = log if model is None else log[log["model"] == model]
    shown = shown.assign(**{"fits the node": shown.apply(fits, axis=1) if len(shown) else []})
    display(shown.dropna(axis=1, how="all").sort_values("F1 validation", ascending=False).round(3))


def plot_log(limit_kib=None):
    """Validation macro-F1 against memory, one dot per experiment, with the node limit (✗: over RAM or MACs)."""
    limit_kib = limit_kib or LIMITS["KiB"]
    colour = {"cnn": "tab:blue", "MyCNN": "tab:blue", "lstm": "tab:orange", "MyLSTM": "tab:orange", "cnn+lstm": "tab:green",
              "MyCNNLSTM": "tab:green", "forest": "tab:brown", "tree": "tab:olive"}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for model, rows in log.groupby("model"):
        ax.scatter(rows["KiB"].astype(float), rows["F1 validation"].astype(float),
                   color=colour.get(model, "tab:purple"), label=model, zorder=3)
    for name, row in log.iterrows():
        ax.annotate(name + ("" if fits(row) else " ✗"), (float(row["KiB"]), float(row["F1 validation"])),
                    fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.axvline(limit_kib, color="tab:red", linestyle="--", label=f"node limit: {limit_kib} KiB")
    ax.set_xscale("log")
    ax.set(xlabel="memory of the model, KiB (log scale)", ylabel="macro-F1 on the validation people",
           title="every dot is one experiment: higher is better, further left is cheaper")
    ax.grid(alpha=0.4, which="both"); ax.legend(fontsize=8); plt.show()


def curves(*names):
    """Training loss and validation macro-F1 after every epoch, for the network rows named (all if none)."""
    names = names or tuple(CURVES)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for n in names:
        e = np.arange(1, len(CURVES[n]["loss"]) + 1)
        ax[0].plot(e, CURVES[n]["loss"], "o-", ms=3, label=n)
        ax[1].plot(e, CURVES[n]["F1 validation"], "o-", ms=3, label=n)
    ax[0].axhline(np.log(n_classes()), color="grey", ls=":", label=f"ln {n_classes()}: a guess")
    ax[0].set(xlabel="epoch", ylabel="training loss (mean over batches)", title="training people")
    ax[1].set(xlabel="epoch", ylabel="macro-F1", ylim=(0, 1), title="validation people, after every epoch")
    for x in ax:
        x.grid(alpha=0.4); x.legend(fontsize=7)
    plt.show()


def confusion(m, name):
    """Confusion matrix of a model on the validation people, each row divided by its total."""
    pred = scores(m, D["val"], SETTINGS[name][1]).argmax(1)
    matrix = confusion_matrix(D["y"][D["val"]], pred, labels=list(range(n_classes())), normalize="true")
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    for r in range(n_classes()):
        for c in range(n_classes()):
            ax.text(c, r, f"{matrix[r, c]:.2f}", ha="center", va="center", color="white" if matrix[r, c] > 0.5 else "black")
    ax.set_xticks(range(n_classes()), class_names(), rotation=30); ax.set_yticks(range(n_classes()), class_names())
    ax.set(xlabel="predicted phase", ylabel="true phase", title=f"{name}: validation people, share of each row")
    plt.show()


def _on_test(name):
    """Retrain the settings of a row on training + validation people; scores of the test people."""
    model, a, parameters = SETTINGS[name]
    m = build(model, parameters, a["seed"])
    fit(m, D["train"] | D["val"], a)
    return m, scores(m, D["test"], a)


def final_test(name, against=None):
    """Part 5, once: retrain the row `name` (and the row `against`, if given) and score the test people."""
    assert not FINAL, "the test set is used once: final_test was already called"
    y = D["y"][D["test"]]
    for key, row in (("", name), ("against ", against)):
        if row is None:
            continue
        m, P = _on_test(row)
        FINAL[key + "name"], FINAL[key + "model"], FINAL[key + "scores"] = row, m, P
        FINAL[key + "F1"] = f1_score(y, P.argmax(1), average="macro", labels=list(range(n_classes())), zero_division=0)
        print(f"{row}: macro-F1 validation {log.loc[row, 'F1 validation']:.3f} → test {FINAL[key + 'F1']:.3f}")
    FINAL["predicted"] = FINAL["scores"].argmax(1)
    return FINAL["model"]


def test_report():
    """After final_test: confusion matrix (counts) and recall, precision, F1 per phase on the test people."""
    true, predicted = D["y"][D["test"]], FINAL["predicted"]
    matrix = confusion_matrix(true, predicted, labels=list(range(n_classes())))
    display(pd.DataFrame(matrix, index=[f"true {n}" for n in class_names()], columns=[f"pred. {n}" for n in class_names()]))
    recall = np.diag(matrix) / np.maximum(matrix.sum(axis=1), 1)
    precision = np.diag(matrix) / np.maximum(matrix.sum(axis=0), 1)
    f1 = np.where(recall + precision > 0, 2 * recall * precision / np.maximum(recall + precision, 1e-12), 0)
    display(pd.DataFrame({"windows": matrix.sum(axis=1), "recall": recall, "precision": precision, "F1": f1},
                         index=class_names()).round(2))
    print(f"accuracy {np.trace(matrix) / matrix.sum():.3f} · macro-F1 = mean of the F1 column = {f1.mean():.3f}")


def scores_on_test(windows=(0, 1), bins=(0.0, 0.5, 0.7, 0.9, 1.0001)):
    """After final_test(name, against=...): the five scores of both rows, on the same test windows.

    Prints the scores of some windows and, for each band of the highest score (the «confidence»),
    how many test windows fall in it and how many of them are right; plots the share of right
    windows against the confidence (a reliability diagram).
    """
    y = D["y"][D["test"]]
    who = [(FINAL["name"], FINAL["scores"])]
    if "against name" in FINAL:
        who.append((FINAL["against name"], FINAL["against scores"]))
    rows = [[f"test window {k} (true: {class_names()[y[k]]})", n] + list(np.round(P[k], 2)) for k in windows for n, P in who]
    display(pd.DataFrame(rows, columns=["window", "row"] + class_names()).set_index(["window", "row"]))
    table, ax = [], plt.subplots(figsize=(5.5, 4))[1]
    for n, P in who:
        conf, right = P.max(1), P.argmax(1) == y
        xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (conf >= lo) & (conf < hi)
            table.append([n, f"{lo:.1f}–{min(hi, 1):.1f}", int(m.sum()), right[m].mean() if m.any() else np.nan,
                          conf[m].mean() if m.any() else np.nan])
            if m.any():
                xs.append(conf[m].mean()); ys.append(right[m].mean())
        ax.plot(xs, ys, "o-", label=n)
    ax.plot([0, 1], [0, 1], ":", color="grey", label="calibrated: right as often as it says")
    ax.set(xlabel="mean confidence in the band", ylabel="share of right windows", xlim=(0, 1), ylim=(0, 1),
           title="test people: does a 0.8 mean right 8 times in 10?")
    ax.grid(alpha=0.4); ax.legend(fontsize=8); plt.show()
    display(pd.DataFrame(table, columns=["row", "confidence", "windows", "share right", "mean confidence"]).round(2))
