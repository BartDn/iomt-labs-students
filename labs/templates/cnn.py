"""MyCNN: a small CNN for windows of C channels × T samples (TUG: 6 × 50, 1 s), for Lab 4 Part 2.

feature extractor: three blocks convolution → ReLU → max-pool (the length halves at each block)
classifier:        flatten → dense → ReLU → output (5 logits)

With the defaults on TUG: 14 581 parameters (57 KiB in float32), 155 744 MACs per window: it fits the node of Part 5.
To experiment, change one argument (run(..., model=MyCNN, kernel=9)) or copy the class and change a line.
"""
import torch.nn as nn

from iomtlab.config import N_CHANNELS, N_CLASSES, WINDOW_SIZE   # 6, 5, 50 for TUG: a fork changes them in config.py


class MyCNN(nn.Module):
    def __init__(self, width=(16, 32, 32), kernel=5, hidden=32, channels=N_CHANNELS, classes=N_CLASSES, T=WINDOW_SIZE):
        super().__init__()
        c1, c2, c3 = width
        self.features = nn.Sequential(                                                     # the feature extractor
            nn.Conv1d(channels, c1, kernel, padding="same"), nn.ReLU(), nn.MaxPool1d(2),   # (B, c1, 25)
            nn.Conv1d(c1, c2, kernel, padding="same"), nn.ReLU(), nn.MaxPool1d(2),         # (B, c2, 12)
            nn.Conv1d(c2, c3, kernel, padding="same"), nn.ReLU(), nn.MaxPool1d(2))         # (B, c3, 6)
        self.classifier = nn.Sequential(                                                   # the classifier
            nn.Flatten(),                                                                  # (B, c3 · 6)
            nn.Linear(c3 * (T // 8), hidden), nn.ReLU(),                                   # (B, hidden)
            nn.Linear(hidden, classes))                                                    # (B, 5): logits

    def forward(self, x):                      # x: (B, C, T), (B, 6, 50) for TUG
        return self.classifier(self.features(x))
