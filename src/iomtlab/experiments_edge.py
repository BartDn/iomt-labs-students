"""Compressed models as rows of the experiments_nn log (Lab 5, project).

    add_row(name, model, technique, kib=None, macs=None, ram_kib=None)   a made model → a row
    distill(teacher, Student, T, alpha, ...)    the training loop of run with a teacher (kd_loss)
    prune(model, amount, structured, epochs)    pruning, retrained on the training windows with their scaling
    EarlyExit(backbone, after, head, rule), train_exits()
    exit_positions(backbone, positions)         F1, mean MACs and shares per set of positions and tau
    exit_macs(), exit_shares()
    pareto_front(), plot_pareto()
    break_even_rate(macs)                       channel rate at which sending the window costs as much as computing it
    NODE_SOURCES                                source of each constant of the node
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

__all__ = ["TECHNIQUE", "add_row", "table", "show_log", "distill", "prune", "EarlyExit", "EXIT_RULES", "max_rule", "entropy_rule", "Fn", "split_stages", "train_exits", "exit_macs", "exit_shares",
           "exit_positions", "plot_exit_positions",
           "pareto_front", "plot_pareto", "break_even_rate", "NODE_SOURCES"]

#: row -> technique; "none" for rows written by run.
TECHNIQUE = {}
#: plot_pareto colours.
COLOURS = {"none": "tab:blue", "quantisation": "tab:green", "distillation": "tab:purple", "early exit": "tab:brown",
           "forest": "tab:olive"}

#: Source of each constant of edge.compress.NODE; «assumption»: declared by the course, no datasheet.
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
    """Score a trained model and write its row in the log; return the row.

    model     nn.Module on the input of scaling, returning logits
    technique "quantisation", "distillation", "early exit", ... (colour in plot_pareto)
    kib, macs, ram_kib, parameters  the cost if not the float32 one (int8 weights, mean MACs of an early
              exit); default: 4 B per parameter, layer_profile, peak_activation_bytes
    source    the «input» column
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
    """The log with the column «technique»."""
    tech = [TECHNIQUE.get(n, "forest" if m in ("forest", "tree") else "none")
            for n, m in zip(en.log.index, en.log["model"])]
    return en.log.assign(technique=tech)


def show_log(technique=None, columns=("technique", "model", "input", "F1 training", "F1 validation", "gap",
                                      "KiB", "MACs", "RAM KiB")):
    """The log with «technique» and «fits the node», best first."""
    t = table()
    if technique is not None:
        t = t[t["technique"].isin([technique] if isinstance(technique, str) else technique)]
    t = t.assign(**{"fits the node": t.apply(en.fits, axis=1) if len(t) else []})
    display(t[list(columns) + ["fits the node"]].sort_values("F1 validation", ascending=False).round(3))


# ══════════════════════════════════════════════════════════ distillation
def prune(model, amount, structured=False, epochs=0, scaling="standard", seed=0):
    """A pruned copy of a network trained with experiments_nn.run (edge.compress.prune_magnitude).

    epochs > 0: retrained on the training windows, with the scaling the network was trained on.
    Score it with add_row(name, m, "pruning", scaling=scaling, kib=..., macs=...): a zero weight still
    takes its bytes unless the node stores the weights sparse, so say how you count them.
    """
    from iomtlab.edge.compress import prune_magnitude
    if scaling not in en.D.get("inputs", {}):
        raise ValueError("call experiments_nn.setup(...) first; scaling is one of experiments_nn.SCALINGS")
    rows = en.D["train"]
    return prune_magnitude(model, amount, structured, y=en.D["y"][rows], epochs=epochs, seed=seed,
                           inputs=en.D["inputs"][scaling][rows])


def _default_augment(augment):
    """None → ("rotate",) if the dataset has triads, else (); a string → a tuple."""
    if augment is None:
        return ("rotate",) if active().triads else ()
    return (augment,) if isinstance(augment, str) else tuple(augment)


def distill(teacher, model, T=4.0, alpha=0.5, epochs=15, lr=1e-3, batch=64, seed=0, augment=None,
            scaling="standard", **parameters):
    """Train a student with a teacher: experiments_nn.fit with kd_loss; return the student in eval mode.

    teacher  a trained network
    model    the student class, built with **parameters after set_seed(seed)
    T, alpha temperature and weight of the teacher term (alpha = 0: labels only, as run)
    augment  default ("rotate",) if the dataset has triads
    scaling  input of teacher and student: a name of experiments_nn.SCALINGS
    """
    augment = _default_augment(augment)
    rows = en.D["train"]
    set_seed(seed)
    student = model(**parameters)
    loader = make_loader(en.D["inputs"]["full scale"][rows], en.D["y"][rows], batch=batch, seed=seed)
    w = inverse_freq_weights(en.D["y"][rows])
    opt = torch.optim.Adam(student.parameters(), lr=lr)                  # student only
    teacher.eval()
    for epoch in range(epochs):
        student.train()
        for xb, yb in loader:
            xb = en.augment_batch(xb, augment)                           # augment at full scale
            xb = en.D["transform"][scaling](xb)                          # then scale
            with torch.no_grad():
                z_teacher = teacher(xb)
            opt.zero_grad()
            loss = kd_loss(student(xb), z_teacher, yb, T=T, alpha=alpha, weight=w)
            loss.backward()
            opt.step()
    return student.eval()


# ══════════════════════════════════════════════════════════ early exit
class Fn(nn.Module):
    """A function as a layer, for stages(): Fn(lambda x: x.permute(0, 2, 1).unsqueeze(1))."""

    def __init__(self, f):
        super().__init__()
        self.f = f

    def forward(self, x):
        return self.f(x)


def split_stages(backbone):
    """(stages, final) with final(stage_n(... stage_1(x))) == backbone(x): backbone.stages() if defined,
    else the three conv → ReLU → max-pool blocks of MyCNN and its classifier."""
    if hasattr(backbone, "stages"):
        stages, final = backbone.stages()
        stages = list(stages)
    else:
        f = backbone.features
        stages, final = [f[0:3], f[3:6], f[6:9]], backbone.classifier
    _check_stages(backbone, stages, final)
    return stages, final


def _check_stages(backbone, stages, final):
    """Raise if final(stages(x)) differs from backbone(x) on two random windows (global seed untouched)."""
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
    """Output of each stage for one zero window (for the shapes)."""
    h, outs = torch.zeros(1, active().n_channels, active().window), []
    with torch.no_grad():
        for st in stages:
            h = st(h)
            outs.append(h)
    return outs


def _exit_head(h, classes):
    """Default head: mean over the axes after the maps → Linear(maps → classes); (B, F) → Linear(F → classes)."""
    if h.dim() == 3:
        return nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(h.shape[1], classes))
    if h.dim() == 2:
        return nn.Sequential(nn.Linear(h.shape[1], classes))
    return nn.Sequential(Fn(lambda z: z.flatten(2).mean(2)), nn.Linear(h.shape[1], classes))


def max_rule(p, tau):
    """Leave when the highest score is ≥ tau (Lab 5)."""
    return p.max(1).values >= tau


def entropy_rule(p, tau):
    """Leave when 1 - H(p) / log K ≥ tau (entropy threshold of BranchyNet, Teerapittayanon et al., ICPR 2016)."""
    h = -(p * p.clamp_min(1e-12).log()).sum(1)
    return 1 - h / math.log(p.shape[1]) >= tau


#: rule(p (B, K) softmax, tau) -> bool (B,), True = leave.
EXIT_RULES = {"max": max_rule, "entropy": entropy_rule}


class EarlyExit(nn.Module):
    """A trained network with extra exits after some of its stages.

    backbone  trained network: MyCNN, or a class with stages()
    after     stages followed by an exit, from 0; default: all but the last
    head      head(h, classes) -> nn.Module, h the stage output for one window; default _exit_head
    rule      "max", "entropy" or rule(p, tau) -> bool (B,); default "max"
    The backbone is frozen (train_exits trains the heads). A window leaves at the first exit where rule is
    True. Here every stage runs on every window; forward returns the scores of the exit that decided.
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
        """Logits of every exit, the backbone output last."""
        z, h, k = [], x, 0
        for i, st in enumerate(self.blocks):
            h = st(h)
            if k < len(self.after) and i == self.after[k]:
                z.append(self.heads[k](h))
                k += 1
        return z + [self.final(h)]

    def which_exit(self, x):
        """Index of the exit of each window: the first where rule is True, else the last."""
        z = self.exits(x)
        out = torch.full((x.shape[0],), self.n_exits - 1, dtype=torch.long)
        for k in reversed(range(self.n_exits - 1)):                   # earliest exit wins
            out[self.rule(torch.softmax(z[k], 1), self.tau)] = k
        return out, z

    def forward(self, x):
        k, z = self.which_exit(x)
        scores = torch.stack([torch.softmax(zk, 1) for zk in z])      # (n_exits, B, K)
        return torch.log(scores[k, torch.arange(x.shape[0])].clamp_min(1e-12))


def train_exits(model, epochs=30, lr=1e-2, batch=64, seed=0, augment=None, scaling="standard"):
    """Train the heads of an EarlyExit (backbone frozen); return it in eval mode.

    Loss: sum of the cross-entropies of the early exits. Default lr 1e-2, 30 epochs: with the recipe of run
    the small heads stay under-trained.
    """
    augment = _default_augment(augment)
    rows = en.D["train"]
    set_seed(seed)
    for p in model.backbone.parameters():                            # frozen
        p.requires_grad_(False)
    model.heads.apply(lambda m: m.reset_parameters() if hasattr(m, "reset_parameters") else None)
    loader = make_loader(en.D["inputs"]["full scale"][rows], en.D["y"][rows], batch=batch, seed=seed)
    loss_fn = nn.CrossEntropyLoss(weight=inverse_freq_weights(en.D["y"][rows]))
    opt = torch.optim.Adam(model.heads.parameters(), lr=lr)
    model.backbone.eval()
    for epoch in range(epochs):
        model.heads.train()
        for xb, yb in loader:
            xb = en.augment_batch(xb, augment)
            xb = en.D["transform"][scaling](xb)
            z = model.exits(xb)[:-1]                                 # early exits only
            opt.zero_grad()
            loss = sum(loss_fn(zk, yb) for zk in z)
            loss.backward()
            opt.step()
    return model.eval()


def _macs_of(modules, x):
    """MACs of each module applied in turn to x; returns (list, output)."""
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
    """MACs to reach each exit, heads computed before it included."""
    x = torch.zeros(1, active().n_channels, active().window)
    stage, h = _macs_of(list(model.blocks), x)
    (final,), _ = _macs_of([model.final], h)
    outs = _probe(list(model.blocks))
    heads = [_macs_of([hd], outs[i])[0][0] for i, hd in zip(model.after, model.heads)]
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
    """Share of windows leaving at each exit, overall and per class; mean MACs."""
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
    """For each set of positions train the heads, then for each tau: macro-F1, mean MACs, shares.

    positions  list of tuples of stages, e.g. [(0,), (1,), (0, 1)]; head, rule as in EarlyExit;
    **train    to train_exits. Returns one row per (positions, tau).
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
    """exit_positions as F1 against the share of the backbone MACs: one line per set of positions."""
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
    """Rows no other row dominates (x <= and y >=, one strict), cheapest first."""
    t = table() if t is None else t
    v = t[[x, y]].astype(float).dropna()           # rows without this cost are skipped
    front = []
    for n, (cx, cy) in v.iterrows():
        dominated = ((v[x] <= cx) & (v[y] >= cy) & ((v[x] < cx) | (v[y] > cy))).any()
        if not dominated:
            front.append(n)
    return list(v.loc[front].sort_values(x).index)


def plot_pareto(x="KiB", limit=None, label="front", ax=None):
    """Validation macro-F1 against x ("KiB" or "MACs", log), by technique, with the front and the limit.

    limit: dashed line (default LIMITS); label: "front", "all" or None.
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
        r = t.loc[n]                                         # alternate labels above and below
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
    """r* = pi Z / E_local, bit/s (block 0.4, «Break-even channel capacity», after Li et al. 2025).

    pi = radio_W; Z = window_bits (default active().window_bits); E_local = macs × e_mac_J.
    Below r* computing on the node costs less energy than sending the window.
    """
    window_bits = active().window_bits if window_bits is None else window_bits
    return radio_W * window_bits / (macs * e_mac_J)
