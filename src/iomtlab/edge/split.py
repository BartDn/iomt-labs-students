"""Cutting a network at a layer boundary, and the cost of each boundary."""
from __future__ import annotations

import torch.nn as nn

__all__ = ["split_model", "cut_points", "cut_cost"]


class _Chain(nn.Module):
    """A run of stages declared by the model; shares the parameters of the original."""

    def __init__(self, owner: nn.Module, stages, label: str):
        super().__init__()
        self.owner = owner
        self._stages = list(stages)
        self.label = label

    def forward(self, x):
        for _, f in self._stages:
            x = f(x)
        return x

    def __repr__(self):
        return f"_Chain({self.label}: {[n for n, _ in self._stages]})"


def split_model(model: nn.Module, at: str) -> tuple[nn.Module, nn.Module]:
    """(head, tail) cut after the stage at of model.stages()."""
    if not hasattr(model, "stages"):
        raise NotImplementedError(
            f"{type(model).__name__} non ha il metodo stages(), che dichiara dove "
            f"si può tagliare")
    stages = list(model.stages())
    names = [n for n, _ in stages]
    if at not in names:
        raise ValueError(f"'{at}' non è un confine; i confini sono {names}")
    i = names.index(at)
    return (_Chain(model, stages[:i + 1], "head"),
            _Chain(model, stages[i + 1:], "tail"))


def cut_points(profile, bits: int = 32) -> list[dict]:
    """Per layer boundary of profile (ModelCost): name, values, bits, mac_head, mac_tail."""
    rows, cum = [], 0
    total = int(profile.macs)
    for L in profile.layers:
        cum += int(L.macs)
        vals = int(L.out_elements)
        rows.append({"name": L.name, "values": vals, "bits": vals * bits,
                     "mac_head": cum, "mac_tail": total - cum})
    return rows


def cut_cost(rows, e_mac_J: float, e_bit_J: float, rate_bps: float,
             hops: int = 1) -> list[dict]:
    """Adds e_node_J, e_link_J (h Z e_bit over hops), e_link_node_J, e_tot_J, t_link_s (h Z / r), hops
    to the rows of cut_points. Reception not counted."""
    if hops < 1:
        raise ValueError("hops deve essere almeno 1")
    out = []
    for r in rows:
        e_node = r["mac_head"] * e_mac_J
        e_tx = r["bits"] * e_bit_J
        e_link = hops * e_tx
        out.append({**r,
                    "e_node_J": e_node,
                    "e_link_J": e_link,
                    "e_link_node_J": e_tx,
                    "e_tot_J": e_node + e_link,
                    "t_link_s": hops * r["bits"] / rate_bps,
                    "hops": int(hops)})
    return out
