"""RF48 and C3 from the project's original fit recipes."""

import random

import numpy as np
from sklearn.ensemble import RandomForestClassifier
import torch
from torch import nn

from iomtlab import config


SEED = 42
BATCH = 128
EPOCHS = 12
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
JITTER_RELATIVE_STD = 0.02
JITTER_BAND_HZ = (20.0, 450.0)
RF_PARAMS = dict(n_estimators=50, max_depth=8, min_samples_leaf=5, class_weight="balanced",
                 random_state=SEED, n_jobs=2, max_features="sqrt")


class C3(nn.Module):
    """C3 del progetto sEMG, adattata dall'impostazione del Lab 4.

    Il ramo PD restituisce il logit binario originale. Il logit di control
    vale zero, così lo score PD via softmax corrisponde alla sigmoid originale.
    Per replicare l'addestramento storico si usa BCE pesata sul logit PD.
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(config.N_CHANNELS, 16, 7, stride=4, padding=3), nn.ReLU(),
            nn.Conv1d(16, 24, 5, stride=4, padding=2), nn.ReLU(),
            nn.Conv1d(24, 32, 3, stride=4, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(32, 1),
        )

    def forward(self, windows):
        pd_logit = self.pd_logit(windows).unsqueeze(1)
        return torch.cat((torch.zeros_like(pd_logit), pd_logit), dim=1)

    def pd_logit(self, windows):
        return self.net(windows).squeeze(1)


def rf48_scores(features, targets, train, held):
    model = RandomForestClassifier(**RF_PARAMS)
    model.fit(np.ascontiguousarray(features[train]), targets[train])
    pd_column = list(model.classes_).index(config.LABEL_MAP["PD"])
    return model.predict_proba(np.ascontiguousarray(features[held]))[:, pd_column]


def configure_c3(threads):
    """Set the CPU execution recipe once per command process, before any fit."""
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def training_scaler(windows, train):
    """Historical scaler: channel-wise mean/std across only the fit samples."""
    total = np.zeros(config.N_CHANNELS, dtype=np.float64)
    squares = np.zeros(config.N_CHANNELS, dtype=np.float64)
    n = 0
    for offset in range(0, len(train), BATCH):
        x = np.asarray(windows[train[offset:offset + BATCH]], dtype=np.float64)
        total += x.sum(axis=(0, 2))
        squares += (x * x).sum(axis=(0, 2))
        n += len(x) * x.shape[-1]
    mean = total / n
    std = np.sqrt(np.maximum(squares / n - mean**2, 1e-16))
    return (torch.tensor(mean, dtype=torch.float32)[None, :, None],
            torch.tensor(std, dtype=torch.float32)[None, :, None])


def fit_c3(windows, targets, train):
    """Original fixed 12 epochs, per-fit BCE weighting and band-limited jitter."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    mean, std = training_scaler(windows, train)
    positive = int(targets[train].sum())
    weight = torch.tensor((len(train) - positive) / positive, dtype=torch.float32)
    net = C3()
    optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
    order_rng = np.random.default_rng(SEED)
    noise_rng = torch.Generator().manual_seed(SEED + 100000)
    frequencies = torch.fft.rfftfreq(config.WINDOW_SIZE, d=1 / config.TARGET_HZ)
    low, high = JITTER_BAND_HZ
    band = (frequencies >= low) & (frequencies <= high)
    expected_std = (2 * int(band.sum()) / config.WINDOW_SIZE)**0.5
    for epoch in range(EPOCHS):
        net.train()
        order = order_rng.permutation(train)
        total_loss = 0.0
        for offset in range(0, len(order), BATCH):
            indices = order[offset:offset + BATCH]
            values = torch.from_numpy(np.array(windows[indices], dtype=np.float32, copy=True))
            noise = torch.randn(values.shape, generator=noise_rng)
            spectrum = torch.fft.rfft(noise, dim=-1)
            noise = torch.fft.irfft(spectrum * band, n=config.WINDOW_SIZE, dim=-1) / expected_std
            values = values + JITTER_RELATIVE_STD * std * noise
            logits = net.pd_logit((values - mean) / std)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(logits, torch.from_numpy(targets[indices]))
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
        if not np.isfinite(total_loss):
            raise ValueError(f"Loss C3 non finita all’epoca {epoch + 1}.")
    return net, mean, std


def c3_scores(windows, targets, train, held):
    net, mean, std = fit_c3(windows, targets.astype(np.float32), train)
    net.eval()
    scores = []
    with torch.inference_mode():
        for offset in range(0, len(held), BATCH):
            idx = held[offset:offset + BATCH]
            x = torch.from_numpy(np.array(windows[idx], dtype=np.float32, copy=True))
            scores.append(torch.sigmoid(net.pd_logit((x - mean) / std)).numpy())
    return np.concatenate(scores)
