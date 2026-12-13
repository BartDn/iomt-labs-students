"""LSTMNet (Lab 4): LSTM over the samples, Linear on the last state. Input (B, C, T), logits (B, K).

hidden 64, one layer, TUG: 18 757 parameters, 896 320 MACs per window (block 2.1b).
"""
from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["LSTMNet"]


class LSTMNet(nn.Module):
    """LSTM over the samples of the window, classifier on the last state. Input (B, C, T)."""

    def __init__(self, in_channels: int | None = None, num_classes: int | None = None,
                 hidden: int = 32, layers: int = 1):
        super().__init__()
        from iomtlab.spec import active
        S = active()
        in_channels = in_channels or S.n_channels
        num_classes = num_classes or S.n_classes
        self.hidden, self.layers = hidden, layers
        self.lstm = nn.LSTM(in_channels, hidden, num_layers=layers, batch_first=True)
        self.out = nn.Linear(hidden, num_classes)

    def config(self) -> dict:
        """The constructor arguments that change the architecture."""
        return {"hidden": self.hidden, "layers": self.layers}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq, _ = self.lstm(x.permute(0, 2, 1))
        return self.out(seq[:, -1])              # last step
