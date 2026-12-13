"""Cost of a model per window, layer by layer: parameters, MACs, activations.

    linear          D * G
    convolution     C_in * C_out * K * T     (T: output length)
    LSTM            4 * (C_in * H + H * H) * T
    GRU             3 * (C_in * H + H * H) * T
Bidirectional layers count twice; bias, normalisations, activations are not counted. Other layers need
macs_per_window(inp, out) -> int; uncounted_modules lists those that have none.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn

from iomtlab.config import N_CHANNELS, WINDOW_SIZE


#: Normalisations: parameters, no MACs by convention (block 3.1).
NORMS = (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm, nn.InstanceNorm1d)


def module_macs(mod: nn.Module, inp, out):
    """(MACs, kind) of one call of mod; None if mod is not counted (used by layer_profile and cut_profile)."""
    if hasattr(mod, "macs_per_window"):
        return int(mod.macs_per_window(inp, out)), "custom"
    if isinstance(mod, nn.Conv1d):
        t = out.shape[-1]
        # C_in / groups
        return (mod.in_channels // mod.groups) * mod.out_channels * mod.kernel_size[0] * t, "conv1d"
    if isinstance(mod, nn.Linear):
        o = out[0] if isinstance(out, tuple) else out
        rows = int(o[0].numel() // mod.out_features)   # a Linear on every step counts T times
        return mod.in_features * mod.out_features * max(rows, 1), "linear"
    if isinstance(mod, (nn.LSTM, nn.GRU)):
        gates = 4 if isinstance(mod, nn.LSTM) else 3
        seq = out[0]
        t = seq.shape[1] if mod.batch_first else seq.shape[0]
        d = 2 if mod.bidirectional else 1
        macs = 0
        for lay in range(mod.num_layers):
            i = mod.input_size if lay == 0 else mod.hidden_size * d
            macs += d * gates * (i * mod.hidden_size + mod.hidden_size ** 2) * t
        return macs, "lstm" if gates == 4 else "gru"
    return None


def counted_modules(model: nn.Module):
    """(name, module) counted, in definition order; children of a macs_per_window module skipped."""
    inside = []
    for name, mod in model.named_modules():
        if any(name.startswith(p) for p in inside):
            continue
        if hasattr(mod, "macs_per_window"):
            inside.append(name + "." if name else "")
            yield name, mod
        elif isinstance(mod, (nn.Conv1d, nn.Linear, nn.LSTM, nn.GRU)):
            yield name, mod


def uncounted_modules(model: nn.Module) -> list[str]:
    """Modules with parameters whose MACs nobody counts (normalisations excluded): they need macs_per_window."""
    counted = dict(counted_modules(model))
    inside = [n + "." if n else "" for n, m in counted.items() if hasattr(m, "macs_per_window")]
    out = []
    for name, mod in model.named_modules():
        if name in counted or isinstance(mod, NORMS) or any(name.startswith(p) for p in inside):
            continue
        if sum(q.numel() for q in mod.parameters(recurse=False)):
            out.append(name or "root")
    return out


@dataclass
class LayerCost:
    """Cost of one layer: parameters, MACs and output values for one window."""
    name: str
    kind: str
    parameters: int
    macs: int
    out_elements: int          # per window

    def out_bytes(self, dtype_bytes: int = 4) -> int:
        """Bytes of the output activation with dtype_bytes per value."""
        return self.out_elements * dtype_bytes


@dataclass
class ModelCost:
    """Cost profile of a model: the list of its profiled layers, in forward order."""
    layers: list[LayerCost] = field(default_factory=list)

    @property
    def parameters(self) -> int:
        """Parameters of the profiled layers (normalisations excluded)."""
        return sum(l.parameters for l in self.layers)

    @property
    def macs(self) -> int:
        """Total MACs for one window."""
        return sum(l.macs for l in self.layers)

    def table(self) -> str:
        """The profile as a text table, one row per layer plus the total."""
        w = max(len(l.name) for l in self.layers) + 2
        out = [f"{'strato':{w}s}{'param':>10s}{'MAC':>12s}{'uscita':>10s}{'byte fp32':>11s}"]
        for l in self.layers:
            out.append(f"{l.name:{w}s}{l.parameters:10,d}{l.macs:12,d}"
                       f"{l.out_elements:10,d}{l.out_bytes():11,d}")
        out.append(f"{'TOTALE':{w}s}{self.parameters:10,d}{self.macs:12,d}")
        return "\n".join(out)

    def to_dict(self) -> dict:
        """The profile as a JSON-serialisable dict."""
        import dataclasses
        return {"layers": [dataclasses.asdict(l) for l in self.layers],
                "total_macs": int(self.macs),
                "total_params": int(self.parameters)}

    def to_json(self, path):
        """Write the profile to path (.json) and return the path."""
        import json
        from pathlib import Path
        p = Path(path).with_suffix(".json")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=1))
        return p


def layer_profile(model: nn.Module, in_channels: int | None = None,
                  seq_len: int | None = None) -> ModelCost:
    """ModelCost from one forward pass with hooks on a zero window (1, in_channels, seq_len)."""
    from iomtlab.spec import active
    in_channels = in_channels or active().n_channels
    seq_len = seq_len or active().window
    cost = ModelCost()
    handles = []

    def hook(name):
        def fn(mod, inp, out):
            p = sum(q.numel() for q in mod.parameters(recurse=False))
            r = module_macs(mod, inp, out) if mod in counted_set else None
            macs, kind = r if r is not None else (0, mod.__class__.__name__.lower())
            o = out[0] if isinstance(out, tuple) else out        # LSTM, GRU: tuple
            cost.layers.append(LayerCost(name, kind, p, macs, int(o[0].numel())))
        return fn

    # counted modules, plus ReLU, pooling, dropout for the activation sizes
    counted = dict(counted_modules(model))
    counted_set = set(counted.values())
    for name, mod in model.named_modules():
        if name in counted or isinstance(mod, (nn.ReLU, nn.AdaptiveAvgPool1d, nn.MaxPool1d, nn.Dropout)):
            handles.append(mod.register_forward_hook(hook(name or "root")))

    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, in_channels, seq_len))
    for h in handles:
        h.remove()
    return cost


def count_parameters(model: nn.Module) -> int:
    """Number of parameters of model, normalisation layers included."""
    return sum(p.numel() for p in model.parameters())


def model_size_bytes(model: nn.Module, dtype_bytes: int = 4) -> int:
    """Parameters × dtype_bytes (4 float32, 1 int8 estimate)."""
    return count_parameters(model) * dtype_bytes


def federated_round_bytes(model: nn.Module, n_clients: int,
                          dtype_bytes: int = 4) -> int:
    """Bytes of one federated round: model down and update up, every client."""
    return 2 * n_clients * count_parameters(model) * dtype_bytes
