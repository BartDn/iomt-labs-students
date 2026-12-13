"""EarlyExit on any network with stages(): positions, MACs, the check that the stages rebuild the network."""
import pytest
import torch
import torch.nn as nn

from iomtlab import experiments_edge as X
from iomtlab.models import layer_profile
from iomtlab.spec import active


class Three(nn.Module):
    """Three conv stages, written as a template would be, with the plug-in stages()."""

    def __init__(self):
        super().__init__()
        c = active().n_channels
        self.convs = nn.ModuleList([nn.Sequential(nn.Conv1d(a, b, 5, padding="same"), nn.ReLU(), nn.MaxPool1d(2))
                                    for a, b in ((c, 8), (8, 8), (8, 8))])
        self.out = nn.Sequential(nn.Flatten(), nn.Linear(8 * (active().window // 8), active().n_classes))

    def forward(self, x):
        for b in self.convs:
            x = b(x)
        return self.out(x)

    def stages(self):
        return list(self.convs), self.out


class Lstm(nn.Module):
    """A 4-D stage (B, maps, T, C) and an LSTM in final, as in DeepConvLSTM."""

    def __init__(self):
        super().__init__()
        c = active().n_channels
        self.conv = nn.Sequential(nn.Conv2d(1, 4, (5, 1)), nn.ReLU())
        self.lstm = nn.LSTM(4 * c, 8, batch_first=True)
        self.out = nn.Linear(8, active().n_classes)

    def forward(self, x):
        z = self.conv(x.permute(0, 2, 1).unsqueeze(1)).permute(0, 2, 1, 3).flatten(2)
        return self.out(self.lstm(z)[0][:, -1])

    def stages(self):
        first = nn.Sequential(X.Fn(lambda x: x.permute(0, 2, 1).unsqueeze(1)), self.conv)
        last = nn.Sequential(X.Fn(lambda z: z.permute(0, 2, 1, 3).flatten(2)), _Last(self.lstm), self.out)
        return [first, nn.Identity()], last


class _Last(nn.Module):
    def __init__(self, lstm):
        super().__init__()
        self.lstm = lstm

    def forward(self, z):
        return self.lstm(z)[0][:, -1]


def test_positions_and_macs():
    m = Three().eval()
    full = layer_profile(m).macs
    for after in [(0,), (1,), (0, 1)]:
        e = X.EarlyExit(m, after=after)
        macs = X.exit_macs(e)
        assert len(macs) == len(after) + 1 == e.n_exits
        heads = sum(h[-1].in_features * h[-1].out_features for h in e.heads)
        assert macs[-1] == full + heads
        assert macs == sorted(macs)
        x = torch.randn(4, active().n_channels, active().window)
        assert len(e.exits(x)) == e.n_exits and e(x).shape == (4, active().n_classes)


def test_exit_after_last_stage_is_refused():
    with pytest.raises(ValueError):
        X.EarlyExit(Three(), after=(2,))


def test_wrong_stages_are_refused():
    class Wrong(Three):
        def stages(self):
            return list(self.convs)[:2], self.out[:1]
    with pytest.raises(ValueError):
        X.EarlyExit(Wrong())


def test_four_d_stage_and_lstm_in_final():
    m = Lstm().eval()
    e = X.EarlyExit(m, after=(0,))
    assert X.exit_macs(e)[-1] == layer_profile(m).macs + e.heads[0][-1].in_features * e.heads[0][-1].out_features


def test_own_head_is_counted_and_trained():
    def conv_head(h, classes):
        return nn.Sequential(nn.Conv1d(h.shape[1], 4, 3, padding="same"), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
                             nn.Flatten(), nn.Linear(4, classes))
    m = Three().eval()
    e = X.EarlyExit(m, after=(0,), head=conv_head)
    t = active().window // 2
    head = 8 * 4 * 3 * t + 4 * active().n_classes
    first = layer_profile(m.convs[0]).macs
    assert X.exit_macs(e)[0] == first + head
    assert X.exit_macs(e)[-1] == layer_profile(m).macs + head
    x = torch.randn(4, active().n_channels, active().window)
    assert e(x).shape == (4, active().n_classes)


def test_head_with_wrong_output_is_refused():
    with pytest.raises(ValueError):
        X.EarlyExit(Three(), after=(0,), head=lambda h, k: nn.Sequential(nn.Flatten(), nn.Linear(h[0].numel(), k + 1)))


def test_rules():
    p = torch.tensor([[1.0, 0.0, 0.0], [1 / 3, 1 / 3, 1 / 3]])
    assert X.max_rule(p, 0.9).tolist() == [True, False]
    assert X.entropy_rule(p, 0.9).tolist() == [True, False]
    e = X.EarlyExit(Three(), after=(0,), rule="entropy")
    assert e.rule is X.entropy_rule
    e = X.EarlyExit(Three(), after=(0,), rule=lambda p, tau: torch.ones(p.shape[0], dtype=torch.bool))
    k, _ = e.which_exit(torch.randn(5, active().n_channels, active().window))
    assert (k == 0).all()
    with pytest.raises(ValueError):
        X.EarlyExit(Three(), after=(0,), rule="margin")
