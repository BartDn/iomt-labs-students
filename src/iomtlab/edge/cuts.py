"""Cuts of a network (Lab 6), from declared constants (config.ENERGY):

  cut_profile  one row per cut of a model with stages(), plus «finestra» and «classe»
  cut_delay    head on the node + link + tail on the server
  run_split    the real split, window by window (pack_int8 on the link)
  train_exit   a linear exit at a cut, head frozen
  exit_curve   threshold → share decided on the node, energy, accuracy

    rows = cut_delay(cut_cost(cut_profile(model, act_bits=8), e_mac, e_bit, rate), 40e6, 2.4e9, rate)
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from iomtlab.config import REPO_ROOT

__all__ = ["CURVE_FILE", "cut_profile", "cut_delay", "run_split", "train_exit", "exit_curve", "code_entropy"]

#: Exit curve written by Lab 6, read by Lab 7.
CURVE_FILE = REPO_ROOT / "work" / "curve.json"

def cut_profile(model: nn.Module, act_bits: int = 8, window_bits: int | None = None,
                in_channels: int | None = None, seq_len: int | None = None,
                n_classes: int | None = None, raw: str = "window") -> list[dict]:
    """One row per cut (name, values, bits, mac_head, mac_tail): raw end, each stage boundary, «classe».

    bits = values × act_bits; the class takes ceil(log2 K) bits; defaults from the active dataset.
    raw: "window" sends the whole window («finestra»), "stream" only the new samples («flusso»).
    """
    from iomtlab.spec import active
    S = active()
    if raw not in ("window", "stream"):
        raise ValueError("raw deve essere 'window' o 'stream'")
    window_bits = window_bits or S.sample_bits
    in_channels, seq_len = in_channels or S.n_channels, seq_len or S.window
    n_classes = n_classes or S.n_classes
    if not hasattr(model, "stages"):
        raise NotImplementedError(f"{type(model).__name__} non ha il metodo stages()")
    from iomtlab.models.cost import counted_modules, module_macs
    count = {"macs": 0}

    def hook(mod, inp, out):
        count["macs"] += module_macs(mod, inp, out)[0]

    handles = [m.register_forward_hook(hook) for _, m in counted_modules(model)]
    stages = list(model.stages())
    inner = []
    model.eval()
    try:
        with torch.no_grad():
            x = torch.zeros(1, in_channels, seq_len)
            for name, f in stages:
                x = f(x)
                inner.append((name, int(x[0].numel()), count["macs"]))
    finally:
        for h in handles:
            h.remove()
    total = count["macs"]
    w_vals = in_channels * seq_len
    if raw == "stream":
        w_vals = in_channels * min(S.step, seq_len)
    rows = [{"name": "finestra" if raw == "window" else "flusso", "values": w_vals,
             "bits": w_vals * window_bits, "mac_head": 0, "mac_tail": total}]
    for name, vals, cum in inner[:-1]:              # last stage: the class
        rows.append({"name": name, "values": vals, "bits": vals * act_bits,
                     "mac_head": cum, "mac_tail": total - cum})
    rows.append({"name": "classe", "values": 1, "bits": int(math.ceil(math.log2(n_classes))),
                 "mac_head": total, "mac_tail": 0})
    return rows


def cut_delay(rows, node_macs_s: float, server_macs_s: float, rate_bps: float,
              hops: int = 1) -> list[dict]:
    """Rows with t = mac_head / node_macs_s + hops × bits / rate_bps + mac_tail / server_macs_s
    (no ACKs, retries, queues)."""
    out = []
    for r in rows:
        t_node = r["mac_head"] / node_macs_s
        t_link = hops * r["bits"] / rate_bps
        t_srv = r["mac_tail"] / server_macs_s
        out.append({**r, "t_node_s": t_node, "t_link_s": t_link, "t_server_s": t_srv,
                    "t_tot_s": t_node + t_link + t_srv})
    return out


@torch.no_grad()
def run_split(model: nn.Module, at: str, X) -> dict:
    """The cut at stage at, window by window: head, pack_int8, unpack_int8, tail.
    Returns packets, logits_split, logits_full, values, header_B."""
    from iomtlab.edge.split import split_model
    from iomtlab.edge.wire import pack_int8, unpack_int8
    from iomtlab.train.data import to_input
    x = X if isinstance(X, torch.Tensor) else to_input(X)
    head, tail = split_model(model, at)
    model.eval()
    packets, z = [], []
    for i in range(len(x)):
        a = head(x[i:i + 1])                        # node
        b = pack_int8(a)                            # link
        packets.append(b)
        z.append(tail(torch.from_numpy(unpack_int8(b))))   # server
    full = torch.cat([model(x[i:i + 512]) for i in range(0, len(x), 512)])
    values = int(a[0].numel()) if len(x) else 0
    return {"packets": packets, "logits_split": torch.cat(z).numpy(),
            "logits_full": full.numpy(), "values": values,
            "header_B": (len(packets[0]) - values) if packets else 0}


def train_exit(model: nn.Module, at: str, Xtr, ytr, epochs: int | None = None,
               seed: int | None = None, n_classes: int | None = None) -> nn.Module:
    """Flatten + Linear exit after stage at, trained on the frozen head outputs (course recipe); exit(head(x))."""
    from iomtlab.edge.split import split_model
    from iomtlab.train.compare import RECIPE, make_loader
    from iomtlab.train.data import to_input
    from iomtlab.train.loops import fit, inverse_freq_weights, set_seed
    from iomtlab.spec import active
    n_classes = n_classes or active().n_classes
    seed = RECIPE["seed"] if seed is None else seed
    epochs = RECIPE["epochs"] if epochs is None else epochs
    head, _ = split_model(model, at)
    model.eval()
    x = to_input(Xtr)
    with torch.no_grad():
        h = torch.cat([head(x[i:i + 512]) for i in range(0, len(x), 512)])
    set_seed(seed)
    ex = nn.Sequential(nn.Flatten(), nn.Linear(int(h[0].numel()), n_classes))
    fit(ex, make_loader(h, ytr, seed=seed), epochs=epochs,
        weights=inverse_freq_weights(np.asarray(ytr), n_classes), lr=RECIPE["lr"], seed=seed)
    return ex.eval()


def exit_curve(z_exit, z_tail, y, thresholds, e_head_J: float, e_link_J: float) -> list[dict]:
    """Per threshold θ: share q decided on the node (max softmax ≥ θ), energy e_head_J + (1 - q) e_link_J,
    accuracy, macro-F1, accuracy of the local decisions."""
    from iomtlab.evaluation import macro_f1
    y = np.asarray(y)
    z = np.asarray(z_exit, dtype=np.float64)
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    conf, local_pred = p.max(1), p.argmax(1)
    tail_pred = np.asarray(z_tail).argmax(1)
    rows = []
    for th in thresholds:
        loc = conf >= th
        pred = np.where(loc, local_pred, tail_pred)
        q = float(loc.mean())
        rows.append({"theta": float(th), "q": q, "energy_J": e_head_J + (1 - q) * e_link_J,
                     "accuracy": float(np.mean(pred == y)), "macro_f1": macro_f1(y, pred),
                     "acc_local": float(np.mean(local_pred[loc] == y[loc])) if loc.any() else None})
    return rows


def code_entropy(model: nn.Module, at: str, X, bits: int = 8) -> dict:
    """Zero-order entropy of the head output quantised to 2**bits levels: estimated bits per window (block 4.1)."""
    from iomtlab.edge.split import split_model
    from iomtlab.train.data import to_input
    head, _ = split_model(model.eval(), at)
    x = X if torch.is_tensor(X) else to_input(X)
    with torch.no_grad():
        z = head(x).detach().cpu().numpy().astype(np.float64)
    lo, hi = z.min(), z.max()
    levels = 2 ** bits - 1
    q = np.zeros(z.shape, dtype=np.int64) if hi == lo else np.round((z - lo) / (hi - lo) * levels).astype(np.int64)
    _, counts = np.unique(q, return_counts=True)
    p = counts / counts.sum()
    h = float(-(p * np.log2(p)).sum())
    per_window = int(np.prod(z.shape[1:]))
    return {"values": per_window, "bits_fixed": per_window * bits, "entropy_per_value": h,
            "bits_entropy": per_window * h}
