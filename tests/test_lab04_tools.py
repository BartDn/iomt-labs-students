"""Lab 4 tools (experiments_nn) and LSTMNet: costs of the theory, and final_test = fit_reference."""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

from iomtlab.models import layer_profile, count_parameters
from iomtlab.models.recurrent import LSTMNet


def test_lstmnet_matches_the_theory():
    m = LSTMNet(hidden=64)
    assert count_parameters(m) == 18_757 and layer_profile(m).macs == 896_320


def _windows():
    rng = np.random.default_rng(0)
    W = {"X": rng.normal(size=(150, 50, 6)).astype(np.float32), "y": np.arange(150) % 5,
         "subject": np.array([f"s{i % 6:02d}" for i in range(150)], dtype=object)}
    sub = W["subject"].astype(str)
    te, va = np.isin(sub, ["s00"]), np.isin(sub, ["s01"])
    return W, ~te & ~va, va, te, {"folds": [["s00"], ["s01"], ["s02", "s03"], ["s04", "s05"]]}


def test_final_test_is_fit_reference_and_runs_once():
    import pytest
    from iomtlab import experiments_nn as E
    from iomtlab.train import fit_reference
    W, tr, va, te, split = _windows()
    E.reset(); E.setup(W, tr, va, te)
    E.run("a", epochs=1, width=(4, 8, 8))
    E.run("b", model="lstm", epochs=1, hidden=8)
    E.run("c", model="cnn+lstm", epochs=1, n_filters=4, n_blocks=1, hidden=8, n_lstm=1)
    assert list(E.log.index) == ["a", "b", "c"]
    net = E.final_test("a")
    r = fit_reference("example_cnn", W, epochs=1, save=False, split=split, width=(4, 8, 8))
    with torch.no_grad():
        assert np.allclose(net.eval()(E.D["x"][te]).numpy(), r["logits"])
    with pytest.raises(AssertionError):
        E.final_test("b")
    E.reset()


def test_train_accepts_a_class_and_my_lstm_equals_lstmnet():
    import torch.nn as nn
    from iomtlab import experiments_nn as E

    class MyLSTM(nn.Module):
        def __init__(self, hidden=8):
            super().__init__()
            self.lstm = nn.LSTM(6, hidden, batch_first=True)
            self.out = nn.Linear(hidden, 5)

        def forward(self, x):
            seq, _ = self.lstm(x.permute(0, 2, 1))
            return self.out(seq[:, -1])

    W, tr, va, te, _ = _windows()
    E.reset(); E.setup(W, tr, va, te)
    E.run("lib", model="lstm", epochs=1, hidden=8)
    E.run("mine", model=MyLSTM, epochs=1)
    assert E.log.loc["mine", "model"] == "MyLSTM"
    assert E.log.loc["mine", "F1 validation"] == E.log.loc["lib", "F1 validation"]
    E.reset()


def test_forest_row_and_final_test_against():
    from iomtlab import experiments_nn as E
    W, tr, va, te, _ = _windows()
    E.reset(); E.setup(W, tr, va, te)
    E.run("net", epochs=1, width=(4, 8, 8))
    E.run("forest", model="forest", max_depth=2, n_estimators=3)
    assert E.log.loc["forest", "input"] == "52 features" and E.log.loc["forest", "nodes"] > 0
    E.final_test("net", against="forest")
    assert {"F1", "against F1", "scores", "against scores"} <= set(E.FINAL)
    E.reset()
