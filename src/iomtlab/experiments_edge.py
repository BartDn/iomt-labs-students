"""Lab 5 tools: compressed models as rows of the Lab 4 log (iomtlab.experiments_nn).

Lab 4 writes a row with run(...), which trains a model. A compressed model is not trained by run:
it is made from a trained one (rounded, distilled, given early exits). One function writes its row,
with the same columns, so the two labs share one log:

    add_row(name, model, technique, kib=None, macs=None, ram_kib=None)

The technique of each row is kept in TECHNIQUE (rows written by run are "none"); table(),
show_log() and plot_pareto() show it as a column.

    distill(teacher, model, T, alpha, ...)  step 4 of run (experiments_nn.fit) with a teacher:
                                            the same batches, rotations and standardisation, and
                                            kd_loss in place of the cross-entropy
    EarlyExit(model, tau, after), train_exits()  extra exits on a trained network (MyCNN, or any class with
                                            stages()): a window leaves at the first exit whose highest score is >= tau
    exit_positions(model, positions)        the same model with exits in different places: F1, mean MACs, shares
    exit_macs(), exit_shares()              MACs to each exit; share of the windows leaving at each one
    pareto_front(), plot_pareto()           the rows no other row beats on both F1 and cost
    break_even_rate(macs)                   the channel rate at which sending the window costs as
                                            much energy as computing it
    NODE_SOURCES                            where each constant of the node comes from
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from iomtlab import experiments_nn as en
from iomtlab.config import ENERGY
from iomtlab.spec import active
from iomtlab.models import layer_profile, count_parameters
from iomtlab.models.memory import peak_activation_bytes
from iomtlab.train import set_seed, make_loader, inverse_freq_weights
from iomtlab.edge.compress import kd_loss

try:
    from IPython.display import display
except ImportError:                      # outside a notebook: print instead
    display = print

__all__ = ["TECHNIQUE", "add_row", "table", "show_log", "distill", "EarlyExit", "EXIT_RULES", "max_rule", "entropy_rule", "Fn", "split_stages", "train_exits", "exit_macs", "exit_shares",
           "exit_positions", "plot_exit_positions",
           "pareto_front", "plot_pareto", "break_even_rate", "NODE_SOURCES"]

#: name of a row -> technique; rows written by run(...) are "none".
TECHNIQUE = {}
#: colour of each technique in plot_pareto.
COLOURS = {"none": "tab:blue", "quantisation": "tab:green", "distillation": "tab:purple", "early exit": "tab:brown",
           "forest": "tab:olive"}

#: Where each constant of the node of the four tests comes from (edge.compress.NODE).
#: «assumption» means a value declared by the course, with no datasheet behind it.
NODE_SOURCES = {
    "flash_B": "250 KiB: class 2 of RFC 7228 (Bormann et al., 2014), Table 1: about 250 KiB of code",
    "ram_B": "50 KiB: class 2 of RFC 7228, Table 1: about 50 KiB of data",
    "macs_per_s": "40 M MAC/s: assumption of the course, not a datasheet",
    "e_mac_J": "0.6 nJ per MAC: kappa f^2 gamma with Table II of Li et al. (2025), QPART, arXiv:2506.23934",
    "e_bit_J": "240 nJ per bit: 60 mW of radio over 250 kbit/s; the rate is IEEE 802.15.4 at 2.4 GHz, the 60 mW an assumption",
    "rate_bps": "250 kbit/s: IEEE 802.15.4, O-QPSK PHY at 2.4 GHz",
    "usable_fraction": "0.60: assumption of the course (share of the channel really usable)",
    "sensor_W": "0.5 mW for 0.5 s per decision: assumption of the course",
    "battery_J": "10.8 kJ: assumption of the course (it equals 1000 mAh at 3 V)",
    "deadline_s": "100 ms: requirement of the use case, declared",
    "decisions_per_s": "2 per second: one 1 s window every 0.5 s (step 25 samples at 50 Hz)",
}


def _rows(rows):
    return en.D["train"] if rows == "train" else en.D["val"]


def add_row(name, model, technique, scaling="standard", kib=None, macs=None, ram_kib=None, parameters=None,
            source="standard + rotate"):
    """Score a model that is already made and write its row in the log of Lab 4.

    model     an nn.Module that takes the input of run (scaling "full scale" or "standard") and returns logits.
    technique a word for the colour and the guide: "quantisation", "distillation", "early exit", ...
    kib, macs, ram_kib, parameters  the cost, when it is not the cost of float32 weights: for example
              int8 weights (1 byte each) or the mean MACs of an early exit. By default they are counted on
              the model as run does: 4 bytes per parameter, layer_profile, peak_activation_bytes.
    source    the «input» column: by default the input of the model of Lab 4 that Lab 5 compresses.
    Returns the row.
    """
    if scaling not in en.D.get("inputs", {}):
        raise ValueError("call experiments_nn.setup(...) first; scaling is 'full scale', 'standard' or one added "
                         "with experiments_nn.register_scaling")
    if name in en.log.index:
        print(f"note: «{name}» was already in the log; its row is replaced")
    a = {"scaling": scaling}
    t0 = time.perf_counter()
    f1_train = en.macro_f1(model, en.D["train"], a).mean()
    per_class = en.macro_f1(model, en.D["val"], a)
    params = count_parameters(model) if parameters is None else parameters
    kib = params * 4 / 1024 if kib is None else kib
    macs = layer_profile(model).macs if macs is None else macs
    ram_kib = peak_activation_bytes(model) / 1024 if ram_kib is None else ram_kib
    family = type(model).__name__
    en.log.loc[name] = [family, source, f1_train, per_class.mean(), f1_train - per_class.mean(),
                        list(active().classes)[int(per_class.argmin())], kib, params, macs, ram_kib, np.nan, np.nan, np.nan,
                        time.perf_counter() - t0]
    TECHNIQUE[name] = technique
    print(f"{name} [{technique}]: macro-F1 training {f1_train:.3f} · validation {per_class.mean():.3f} · "
          f"{kib:.1f} KiB · " + f"{macs:,.0f}".replace(",", " ") + " MACs")
    return en.log.loc[name]


def table():
    """The log of Lab 4 with the column «technique» («none» for the rows written by run)."""
    tech = [TECHNIQUE.get(n, "forest" if m in ("forest", "tree") else "none")
            for n, m in zip(en.log.index, en.log["model"])]
    return en.log.assign(technique=tech)


def show_log(technique=None, columns=("technique", "model", "input", "F1 training", "F1 validation", "gap",
                                      "KiB", "MACs", "RAM KiB")):
    """The log with «technique» and «fits the node», best validation macro-F1 first."""
    t = table()
    if technique is not None:
        t = t[t["technique"].isin([technique] if isinstance(technique, str) else technique)]
    t = t.assign(**{"fits the node": t.apply(en.fits, axis=1) if len(t) else []})
    display(t[list(columns) + ["fits the node"]].sort_values("F1 validation", ascending=False).round(3))


# ══════════════════════════════════════════════════════════ distillation
def _default_augment(augment):
    """None → ("rotate",) if the active dataset has triads (TUG: yes), () otherwise; a string → a tuple."""
    if augment is None:
        return ("rotate",) if active().triads else ()
    return (augment,) if isinstance(augment, str) else tuple(augment)


def distill(teacher, model, T=4.0, alpha=0.5, epochs=15, lr=1e-3, batch=64, seed=0, augment=None,
            scaling="standard", **parameters):
    """A student trained with a teacher: experiments_nn.fit with three lines changed (marked «new»).

    teacher  a trained network on standardised input (the row «cnn, standard + rotate»)
    model    the class of the student, built with **parameters after set_seed(seed), as build() does
    T, alpha the temperature and the weight of the teacher's term in kd_loss (alpha = 0: labels only,
             which gives exactly run(..., scaling="standard", augment=augment))
    augment  default: ("rotate",) when the dataset has triads (spec.triads), none otherwise
    scaling  the input of teacher and student: a name of experiments_nn.SCALINGS ("standard" or one registered)
    Returns the trained student, in eval mode.
    """
    augment = _default_augment(augment)
    rows = en.D["train"]
    set_seed(seed)                                                       # 3 build: the seed, then the class
    student = model(**parameters)
    loader = make_loader(en.D["inputs"]["full scale"][rows], en.D["y"][rows], batch=batch, seed=seed)
    w = inverse_freq_weights(en.D["y"][rows])                            # the class weights of run
    opt = torch.optim.Adam(student.parameters(), lr=lr)                  # only the student's weights
    teacher.eval()                                                       # new: the teacher only answers
    for epoch in range(epochs):
        student.train()
        for xb, yb in loader:
            xb = en.augment_batch(xb, augment)                           # turn at full scale ...
            xb = en.D["transform"][scaling](xb)                          # ... then scale
            with torch.no_grad():                                        # new: no gradient through the teacher
                z_teacher = teacher(xb)
            opt.zero_grad()
            loss = kd_loss(student(xb), z_teacher, yb, T=T, alpha=alpha, weight=w)   # new: in place of the CE
            loss.backward()
            opt.step()
    return student.eval()


# ══════════════════════════════════════════════════════════ early exit
class Fn(nn.Module):
    """A function as a layer without weights, for stages(): Fn(lambda x: x.permute(0, 2, 1).unsqueeze(1))."""

    def __init__(self, f):
        super().__init__()
        self.f = f

    def forward(self, x):
        return self.f(x)


def split_stages(backbone):
    """(stages, final) of a network: final(stage_n(... stage_1(x))) must equal backbone(x) in eval mode.

    The plug-in: a class that defines stages() -> (list of modules, final module) says where it can be cut.
    Without it, the MyCNN of the course: three stages conv → ReLU → max-pool (features[0:3], [3:6], [6:9]),
    final = backbone.classifier.
    """
    if hasattr(backbone, "stages"):
        stages, final = backbone.stages()
        stages = list(stages)
    else:
        f = backbone.features
        stages, final = [f[0:3], f[3:6], f[6:9]], backbone.classifier
    _check_stages(backbone, stages, final)
    return stages, final


def _check_stages(backbone, stages, final):
    """Raise if final(stages(x)) differs from backbone(x) on two random windows (eval mode, own generator:
    the global seed is not touched)."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, active().n_channels, active().window, generator=g)
    was = backbone.training
    backbone.eval()
    err = None
    try:
        with torch.no_grad():
            h = x
            for st in stages:
                h = st(h)
            ok = torch.allclose(final(h), backbone(x), atol=1e-5)
    except RuntimeError as e:
        ok, err = False, e
    finally:
        backbone.train(was)
    if not ok:
        raise ValueError("stages() does not rebuild the network: final(stage_n(... stage_1(x))) != backbone(x)"
                         + (f" ({err})" if err else ""))


def _probe(stages):
    """The output of each stage for one zero window of the active dataset (shapes only)."""
    h, outs = torch.zeros(1, active().n_channels, active().window), []
    with torch.no_grad():
        for st in stages:
            h = st(h)
            outs.append(h)
    return outs


def _exit_head(h, classes):
    """mean over time (and over every axis after the maps) → Linear(maps → classes); (B, F) → Linear(F → classes)."""
    if h.dim() == 3:
        return nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(h.shape[1], classes))
    if h.dim() == 2:
        return nn.Sequential(nn.Linear(h.shape[1], classes))
    return nn.Sequential(Fn(lambda z: z.flatten(2).mean(2)), nn.Linear(h.shape[1], classes))


def max_rule(p, tau):
    """Exit rule of Lab 5: the window leaves when its highest score is at least tau."""
    return p.max(1).values >= tau


def entropy_rule(p, tau):
    """Exit rule on the entropy of the scores (BranchyNet, Teerapittayanon et al., ICPR 2016, uses a threshold on
    the entropy): the window leaves when 1 - H(p) / log K is at least tau, so tau stays in [0, 1] as for max_rule."""
    h = -(p * p.clamp_min(1e-12).log()).sum(1)
    return 1 - h / math.log(p.shape[1]) >= tau


#: Exit rules by name: rule(p, tau) with p (B, K) the softmax of one exit returns a bool (B,), True = leave here.
EXIT_RULES = {"max": max_rule, "entropy": entropy_rule}


class EarlyExit(nn.Module):
    """A trained network with extra exits after some of its stages.

    backbone  a trained network: the MyCNN of the course, or any class with a stages() method (split_stages)
    after     the stages followed by an exit, counted from 0; default: every stage but the last
              (MyCNN: (0, 1), after block 1 and after block 2, as in Lab 5)
    head      how an exit is built: head(h, classes) -> nn.Module, with h the output of the stage for one window
              (shape (1, maps, T) or (1, F)); the module takes that output and returns (B, classes) logits.
              Default _exit_head: mean over time → Linear(maps → K)
    rule      when a window leaves: a name of EXIT_RULES ("max", "entropy") or rule(p, tau) -> bool (B,), with p the
              softmax (B, K) of one exit. Default "max", as in Lab 5
    The backbone is frozen: only the heads are trained (train_exits), so the last exit is the backbone as it is.
    A window leaves at the first exit where rule is True; otherwise it goes on. On a node the later stages run only
    for the windows that go on; here every stage runs on every window and forward keeps, window by window, the scores
    of the exit that decided. exit_macs counts the heads layer by layer (Conv1d, Linear, LSTM, GRU).
    """

    def __init__(self, backbone, tau=0.7, classes=None, after=None, head=None, rule="max"):
        super().__init__()
        stages, final = split_stages(backbone)
        self.backbone, self.tau = backbone, tau
        classes = classes or active().n_classes
        self.after = tuple(range(len(stages) - 1)) if after is None else tuple(sorted(set(after)))
        if not self.after or self.after[0] < 0 or self.after[-1] >= len(stages) - 1:
            raise ValueError(f"after must hold stages between 0 and {len(stages) - 2}: an exit after the last stage "
                             f"is the backbone's own output")
        self.blocks, self.final = nn.ModuleList(stages), final
        outs = _probe(stages)
        self.heads = nn.ModuleList([(head or _exit_head)(outs[i], classes) for i in self.after])
        if isinstance(rule, str):
            if rule not in EXIT_RULES:
                raise ValueError(f"rule {rule!r}: one of {list(EXIT_RULES)}, or a function rule(p, tau)")
            rule = EXIT_RULES[rule]
        self.rule = rule
        with torch.no_grad():
            for i, hd in zip(self.after, self.heads):
                z = hd(outs[i])
                if z.shape != (1, classes):
                    raise ValueError(f"the head after stage {i} returns {tuple(z.shape)}, not (1, {classes})")

    @property
    def n_exits(self):
        return len(self.after) + 1

    def exits(self, x):
        """The logits of every exit: [exit 1, ..., the final output of the backbone]."""
        z, h, k = [], x, 0
        for i, st in enumerate(self.blocks):
            h = st(h)
            if k < len(self.after) and i == self.after[k]:
                z.append(self.heads[k](h))
                k += 1
        return z + [self.final(h)]

    def which_exit(self, x):
        """0 ... n_exits - 1 for every window: the first exit where rule is True (the last if none)."""
        z = self.exits(x)
        out = torch.full((x.shape[0],), self.n_exits - 1, dtype=torch.long)
        for k in reversed(range(self.n_exits - 1)):                   # the earliest sure exit wins
            out[self.rule(torch.softmax(z[k], 1), self.tau)] = k
        return out, z

    def forward(self, x):
        k, z = self.which_exit(x)
        scores = torch.stack([torch.softmax(zk, 1) for zk in z])      # (n_exits, B, K)
        return torch.log(scores[k, torch.arange(x.shape[0])].clamp_min(1e-12))


def train_exits(model, epochs=30, lr=1e-2, batch=64, seed=0, augment=None, scaling="standard"):
    """Train the heads of an EarlyExit with the recipe of run; the backbone does not change.

    The loop of experiments_nn.fit: the same loader, rotations, standardisation and class weights;
    the loss is the sum of the cross-entropies of the early exits. The heads are small (MyCNN: 250 weights):
    with the step of run (lr 1e-3, 15 epochs) they stay under-trained and give low scores, so few
    windows leave early; lr 1e-2 for 30 epochs trains them. augment: as in distill. Returns model, in eval mode.
    """
    augment = _default_augment(augment)
    rows = en.D["train"]
    set_seed(seed)
    for p in model.backbone.parameters():                            # frozen: no gradient, no step
        p.requires_grad_(False)
    model.heads.apply(lambda m: m.reset_parameters() if hasattr(m, "reset_parameters") else None)
    loader = make_loader(en.D["inputs"]["full scale"][rows], en.D["y"][rows], batch=batch, seed=seed)
    loss_fn = nn.CrossEntropyLoss(weight=inverse_freq_weights(en.D["y"][rows]))
    opt = torch.optim.Adam(model.heads.parameters(), lr=lr)          # only the heads learn
    model.backbone.eval()
    for epoch in range(epochs):
        model.heads.train()
        for xb, yb in loader:
            xb = en.augment_batch(xb, augment)
            xb = en.D["transform"][scaling](xb)
            z = model.exits(xb)[:-1]                                 # the early exits; the last is the frozen backbone
            opt.zero_grad()
            loss = sum(loss_fn(zk, yb) for zk in z)
            loss.backward()
            opt.step()
    return model.eval()


def _macs_of(modules, x):
    """MACs of each module in turn on input x (forward hooks with models.cost.module_macs); returns (list, output)."""
    from iomtlab.models.cost import module_macs, counted_modules
    out = []
    with torch.no_grad():
        for m in modules:
            total, handles = [0], []
            for _, mod in counted_modules(m):
                handles.append(mod.register_forward_hook(
                    lambda mod, inp, o, t=total: t.__setitem__(0, t[0] + (module_macs(mod, inp, o) or (0,))[0])))
            x = m(x)
            for h in handles:
                h.remove()
            out.append(total[0])
    return out, x


def exit_macs(model):
    """MACs to reach each exit: [exit 1, ..., final], each including the heads computed before it."""
    x = torch.zeros(1, active().n_channels, active().window)
    stage, h = _macs_of(list(model.blocks), x)
    (final,), _ = _macs_of([model.final], h)
    outs = _probe(list(model.blocks))
    heads = [_macs_of([hd], outs[i])[0][0] for i, hd in zip(model.after, model.heads)]   # each head, layer by layer
    out, run, k = [], 0, 0
    for i, m in enumerate(stage):
        run += m
        if k < len(model.after) and i == model.after[k]:
            run += heads[k]
            out.append(run)
            k += 1
    return out + [run + final]


@torch.no_grad()
def exit_shares(model, rows="val", scaling="standard"):
    """Share of the windows of rows that leave at each exit, overall and per phase; and the mean MACs."""
    model.eval()
    n = model.n_exits
    x = en.D["inputs"][scaling][_rows(rows)]
    k = torch.cat([model.which_exit(x[i:i + en.EVAL_BATCH])[0] for i in range(0, len(x), en.EVAL_BATCH)])
    k, y = k.numpy(), en.D["y"][_rows(rows)]
    share = np.bincount(k, minlength=n) / len(k)
    per_phase = {list(active().classes)[c]: np.bincount(k[y == c], minlength=n) / max((y == c).sum(), 1)
                 for c in range(active().n_classes)}
    per_phase = pd.DataFrame(per_phase, index=[f"exit {i + 1}" for i in range(n - 1)] + ["final"]).T
    mean_macs = float(share @ np.array(exit_macs(model)))
    return {"share": share, "per phase": per_phase, "mean MACs": mean_macs}


@torch.no_grad()
def exit_positions(backbone, positions, taus=(0.5, 0.7, 0.9), rows="val", scaling="standard", head=None,
                   rule="max", **train):
    """The analysis of where to put the exits: for each set of positions, train the heads, then for each tau
    the macro-F1 on rows, the mean MACs and the shares. Returns a DataFrame, one row per (positions, tau).

    positions  a list of tuples of stages, e.g. [(0,), (1,), (0, 1)] for MyCNN
    head, rule as in EarlyExit
    **train    passed to train_exits (epochs, lr, seed, augment)
    """
    from sklearn.metrics import f1_score
    out = []
    X, y = en.D["inputs"][scaling][_rows(rows)], en.D["y"][_rows(rows)]
    full = layer_profile(backbone).macs
    for pos in positions:
        with torch.enable_grad():
            m = train_exits(EarlyExit(backbone, after=pos, head=head, rule=rule), scaling=scaling, **train)
        macs = exit_macs(m)
        for tau in taus:
            m.tau = tau
            r = exit_shares(m, rows=rows, scaling=scaling)
            f1 = f1_score(y, en.logits_in_batches(m, X).argmax(1).numpy(), average="macro")
            out.append({"exits after": str(tuple(p + 1 for p in m.after)), "tau": tau, "F1": round(float(f1), 3),
                        "mean MACs": round(r["mean MACs"]), "% of backbone": round(100 * r["mean MACs"] / full, 1),
                        "shares": " / ".join(f"{v:.2f}" for v in r["share"])})
    return pd.DataFrame(out)


def plot_exit_positions(t, ax=None):
    """The table of exit_positions as F1 against the share of the backbone's MACs: one line per set of positions,
    one point per tau (labelled)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3.6))
    for pos, g in t.groupby("exits after", sort=False):
        g = g.sort_values("% of backbone")
        ax.plot(g["% of backbone"], g["F1"], "o-", label=f"exits after {pos}")
        for _, r in g.iterrows():
            ax.annotate(f"τ {r['tau']}", (r["% of backbone"], r["F1"]), textcoords="offset points", xytext=(4, -10),
                        fontsize=7)
    ax.set_xlabel("mean MACs, % of the backbone")
    ax.set_ylabel("macro-F1")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    return ax


# ══════════════════════════════════════════════════════════ Pareto
def pareto_front(t=None, x="KiB", y="F1 validation"):
    """Names of the rows that no other row dominates: none has x <= and y >=, with at least one strict.

    Returned from the cheapest to the most expensive: along the front, every step to the
    right buys some y.
    """
    t = table() if t is None else t
    v = t[[x, y]].astype(float).dropna()           # a row without this cost (the forest has no MACs) is not compared
    front = []
    for n, (cx, cy) in v.iterrows():
        dominated = ((v[x] <= cx) & (v[y] >= cy) & ((v[x] < cx) | (v[y] > cy))).any()
        if not dominated:
            front.append(n)
    return list(v.loc[front].sort_values(x).index)


def plot_pareto(x="KiB", limit=None, label="front", ax=None):
    """Validation macro-F1 against x ("KiB" or "MACs", log scale), coloured by technique, with the front and the limit.

    limit: the node limit on x, a vertical dashed line; by default LIMITS of Lab 4.
    label: "front" names only the rows on the front, "all" every row, None none.
    """
    from matplotlib.ticker import FuncFormatter
    t = table()
    t = t[t[x].notna()]
    limit = limit or en.LIMITS[x]
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 5))
    for tech, rows in t.groupby("technique"):
        ax.scatter(rows[x].astype(float), rows["F1 validation"].astype(float), s=36, zorder=3,
                   color=COLOURS.get(tech, "tab:gray"), label=tech)
    front = pareto_front(t, x=x)
    fx, fy = t.loc[front, x].astype(float).values, t.loc[front, "F1 validation"].astype(float).values
    right = max(float(t[x].max()), limit) * 1.15
    ax.step(np.r_[fx, right], np.r_[fy, fy[-1]], where="post", color="black", lw=1.2, zorder=2, label="Pareto front")
    names = {"front": front, "all": list(t.index)}.get(label, [])
    for k, n in enumerate(names):
        r = t.loc[n]                                         # above and below in turn: close dots do not overlap
        ax.annotate(n, (float(r[x]), float(r["F1 validation"])), fontsize=8, xytext=(4, 6 if k % 2 else -12),
                    textcoords="offset points")
    unit = "KiB" if x == "KiB" else "MACs"
    ax.axvline(limit, color="tab:red", ls="--", label=f"node limit: {limit:,.0f} {unit}".replace(",", " "))
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " ")))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    if x == "KiB":
        ax.set_xticks([2, 4, 8, 16, 32, 64])
    ax.set_xlim(right=right)
    ax.set(xlabel=f"{'memory of the model, KiB' if x == 'KiB' else 'MACs per window'} (log scale)",
           ylabel="macro-F1, validation people",
           title=f"every dot is one row of the log; the black steps are the Pareto front in {unit}")
    ax.grid(alpha=0.4, which="both")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return ax


# ══════════════════════════════════════════════════════════ break-even
def break_even_rate(macs, window_bits=None, radio_W=60e-3, e_mac_J=ENERGY["e_mac_J"]):
    """r* = pi Z / E_local (block 0.4 «Continuum», «Break-even channel capacity», after Li et al. 2025).

    pi = radio_W, the transmit power; Z = window_bits, the bits of the raw window
    (default: active().window_bits, for TUG 6 x 50 x 16 = 4800); E_local = macs x e_mac_J, the energy of one
    inference on the node. Below r*, computing on the node costs less energy than
    sending the window. Returns r* in bit/s.
    """
    window_bits = active().window_bits if window_bits is None else window_bits
    return radio_W * window_bits / (macs * e_mac_J)
