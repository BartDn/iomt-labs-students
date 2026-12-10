"""Three templates from the literature, written as classes from the text of the papers.

PaperDeepConvLSTM  Ordóñez and Roggen, Sensors 16(1):115, 2016, section 3.1: C(64)-C(64)-C(64)-C(64)-R(128)-R(128)-Sm
PaperBaselineCNN   the same paper, section 3.2: C(64)-C(64)-C(64)-C(64)-D(128)-D(128)-Sm
RangeCNN           Hammerla, Halloran and Plötz, IJCAI 2016, section 3.2 and Table 1: the paper gives ranges,
                   not one network; the defaults are values we chose inside the ranges, and say so.

DeepConvLSTM as described in Ordóñez and Roggen, Sensors 16(1):115, 2016 (section 3.1, Table 1).

What the paper fixes, and what this class reproduces:
  - four convolutional layers, 64 feature maps each, kernel 5 along time only (section 3, "C(64)-C(64)-C(64)-C(64)");
    the kernels are the same for every sensor channel: the channels stay separate until the LSTM
    (Table 1: layer 2 has 64 × 5 weights, layer 6 reads 64 × 113 = 7232 values per step on Opportunity);
  - ReLU after each convolution, no pooling;
  - two LSTM layers of 128 units ("R(128)-R(128)"), the class read from the last time step;
  - dropout p = 0.5 on the inputs of the dense layers (section 3.3).
What it does not reproduce: the padding (the paper uses no padding, so each convolution shortens the
window by 4 samples; here too), the optimiser (RMSProp, lr 1e-3, ρ 0.9, batch 100; here the course recipe).
"""
import torch
import torch.nn as nn

from iomtlab.config import N_CHANNELS, N_CLASSES, WINDOW_SIZE


class SharedTemporalConv(nn.Conv2d):
    """A Conv2d with kernel (k, 1): the same temporal filters slide on every channel separately.

    Input (B, maps_in, T, C) → output (B, maps_out, T - k + 1, C). Conv2d is not among the layers the
    library counts (Conv1d, Linear, LSTM, GRU), so this layer declares its MACs with macs_per_window:
    without it, layer_profile would count zero MACs for the four convolutions.
    """

    def __init__(self, maps_in, maps_out, k):
        super().__init__(maps_in, maps_out, (k, 1))

    def macs_per_window(self, inp, out):
        _, m_out, t, c = out.shape                     # one window: output maps × length × channels
        return self.in_channels * m_out * self.kernel_size[0] * t * c   # every output value: maps_in × k products


class PaperDeepConvLSTM(nn.Module):
    """DeepConvLSTM (Ordóñez and Roggen, Sensors 2016, section 3.1); defaults = the paper.

    Input (B, C, T) as given by to_input, output (B, K) logits.
    """

    def __init__(self, maps=64, kernel=5, n_conv=4, hidden=128, n_lstm=2, dropout=0.5,
                 channels=N_CHANNELS, classes=N_CLASSES):
        super().__init__()
        sizes = [1] + [maps] * n_conv                                     # 1 map at the input: the raw signal
        layers = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers += [SharedTemporalConv(a, b, kernel), nn.ReLU()]       # convolution → ReLU, no pooling
        self.convs = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(maps * channels, hidden, num_layers=n_lstm, batch_first=True,
                            dropout=dropout if n_lstm > 1 else 0.0)        # dropout between the two LSTM layers
        self.out = nn.Linear(hidden, classes)

    def forward(self, x):                              # x: (B, C, T)
        z = x.permute(0, 2, 1).unsqueeze(1)            # (B, 1, T, C): time on the rows, channels on the columns
        z = self.convs(z)                              # (B, maps, T', C), T' = T - n_conv · (kernel - 1)
        z = z.permute(0, 2, 1, 3).flatten(2)           # (B, T', maps · C): one vector per time step
        seq, _ = self.lstm(self.drop(z))               # (B, T', hidden)
        return self.out(self.drop(seq[:, -1]))         # the last step → K logits


class PaperBaselineCNN(nn.Module):
    """The baseline CNN of Ordóñez and Roggen (Sensors 2016, section 3.2): the convolutions of DeepConvLSTM, then two dense layers.

    "Layers 6 and 7 are non-recurrent dense layers": D(128)-D(128), ReLU, then the softmax layer. The dense layer 6 reads
    every map of every channel at every remaining time step (Table 1: 57 856 × 128 weights on Opportunity).
    """

    def __init__(self, maps=64, kernel=5, n_conv=4, dense=128, dropout=0.5, channels=N_CHANNELS, classes=N_CLASSES,
                 T=WINDOW_SIZE):
        super().__init__()
        sizes = [1] + [maps] * n_conv
        layers = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers += [SharedTemporalConv(a, b, kernel), nn.ReLU()]
        self.convs = nn.Sequential(*layers)
        steps = T - n_conv * (kernel - 1)                           # no padding: each convolution removes kernel - 1 samples
        self.dense = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(maps * steps * channels, dense), nn.ReLU(),
                                   nn.Dropout(dropout), nn.Linear(dense, dense), nn.ReLU(), nn.Dropout(dropout))
        self.out = nn.Linear(dense, classes)

    def forward(self, x):                              # x: (B, C, T)
        z = self.convs(x.permute(0, 2, 1).unsqueeze(1))   # (B, maps, T', C)
        return self.out(self.dense(z))


class RangeCNN(nn.Module):
    """A CNN inside the ranges of Hammerla et al., IJCAI 2016 (section 3.2, Table 1).

    The paper fixes: temporal convolutions, max-pooling of width 2 after each, at least one fully connected layer
    before the softmax, dropout 0.1 after the first pooling and 0.25 after the second. It gives ranges for the rest:
    1-3 convolutional layers, kernel widths about 3-9, 16-256 filters, and the 0.5 dropout of deeper layers. The
    defaults are our choices inside the ranges. One interpretation: the paper does not say whether the channels are
    kept separate; here the convolution mixes them (Conv1d).
    """

    def __init__(self, n_conv=3, filters=32, kernel=5, dense=64, channels=N_CHANNELS, classes=N_CLASSES, T=WINDOW_SIZE):
        super().__init__()
        drop = [0.1, 0.25, 0.5]
        layers, c = [], channels
        for i in range(n_conv):
            layers += [nn.Conv1d(c, filters, kernel, padding="same"), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(drop[i])]
            c = filters
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(filters * (T // 2 ** n_conv), dense), nn.ReLU(),
                                        nn.Dropout(0.5), nn.Linear(dense, classes))

    def forward(self, x):                              # x: (B, C, T)
        return self.classifier(self.features(x))

    def stages(self):
        """Plug-in of EarlyExit: one stage per conv → ReLU → pool → dropout."""
        f = list(self.features)
        stages = [nn.Sequential(*f[i:i + 4]) for i in range(0, len(f), 4)]
        return stages, self.classifier
