"""Lab 5 tools (experiments_edge): rows of compressed models in the log of Lab 4, and the helpers for MyCNN."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as Fn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labs"))
from templates import MyCNN                                     # noqa: E402
from iomtlab import experiments_nn as E                         # noqa: E402
from iomtlab import experiments_edge as X                       # noqa: E402
from iomtlab.edge.compress import kd_loss, quantize_state, dequantize_state   # noqa: E402


def _setup():
    rng = np.random.default_rng(0)
    W = {"X": rng.normal(size=(150, 50, 6)).astype(np.float32), "y": np.arange(150) % 5,
         "subject": np.array([f"s{i % 6:02d}" for i in range(150)], dtype=object)}
    sub = W["subject"].astype(str)
    te, va = np.isin(sub, ["s00"]), np.isin(sub, ["s01"])
    E.reset(); X.TECHNIQUE.clear()
    E.setup(W, ~te & ~va, va, te)


def test_add_row_has_the_columns_of_run_and_run_still_works():
    _setup()
    m = E.run("cnn", model=MyCNN, epochs=1, scaling="standard", augment="rotate")
    r = X.add_row("same model", m, "none", source="standard + rotate")
    assert list(r.index) == list(E.log.columns)
    assert r["F1 validation"] == E.log.loc["cnn", "F1 validation"]          # same model, same score
    assert r["KiB"] == E.log.loc["cnn", "KiB"] and r["MACs"] == E.log.loc["cnn", "MACs"]
    q = dequantize_state(quantize_state(m), m)
    X.add_row("int8", q, "int8", kib=1.0)
    E.run("after", model=MyCNN, epochs=1, scaling="standard")             # the log keeps the Lab 4 columns
    t = X.table()
    assert t.loc["int8", "technique"] == "int8" and t.loc["after", "technique"] == "none"
    assert t.loc["int8", "KiB"] == 1.0
    E.reset()


def test_add_row_needs_setup():
    E.D.clear()
    with pytest.raises(ValueError):
        X.add_row("x", MyCNN(), "none")


def test_early_exit_tau_chooses_the_exit():
    torch.manual_seed(0)
    m = X.EarlyExit(MyCNN().eval())
    x = torch.randn(9, 6, 50)
    with torch.no_grad():
        z = m.exits(x)
        m.tau = 1.01                                         # never sure: every window to the end
        k, _ = m.which_exit(x)
        assert (k == 2).all()
        assert torch.allclose(torch.softmax(m(x), 1), torch.softmax(m.backbone(x), 1), atol=1e-6)
        assert torch.allclose(z[2], m.backbone(x), atol=1e-6)
        m.tau = 0.0                                          # always sure: every window at exit 1
        assert (m.which_exit(x)[0] == 0).all()
        assert torch.allclose(torch.softmax(m(x), 1), torch.softmax(z[0], 1), atol=1e-6)


def test_train_exits_leaves_the_backbone_unchanged():
    _setup()
    torch.manual_seed(0)
    backbone = MyCNN().eval()
    before = [p.detach().clone() for p in backbone.parameters()]
    m = X.train_exits(X.EarlyExit(backbone), epochs=1)
    assert all(torch.equal(a, b) for a, b in zip(before, backbone.parameters()))
    shares = X.exit_shares(m)
    assert np.isclose(shares["share"].sum(), 1.0) and shares["per phase"].shape == (5, 3)
    E.reset()


def test_exit_macs_of_mycnn():
    assert X.exit_macs(X.EarlyExit(MyCNN())) == [24_000 + 80, 24_000 + 80 + 64_000 + 160, 155_744 + 80 + 160]


def test_pareto_front_drops_the_dominated_rows():
    t = pd.DataFrame({"KiB": [57.0, 15.0, 15.0, 4.1, 60.0], "F1 validation": [0.785, 0.785, 0.756, 0.72, 0.70]},
                     index=["float", "int8", "half", "student", "worse"])
    assert X.pareto_front(t) == ["student", "int8"]          # cheapest first; float, half and worse are beaten


def test_kd_loss_with_alpha_zero_is_the_weighted_cross_entropy():
    torch.manual_seed(0)
    zs, zt, y, w = torch.randn(8, 5), torch.randn(8, 5), torch.arange(8) % 5, torch.rand(5) + 0.5
    assert torch.isclose(kd_loss(zs, zt, y, T=4.0, alpha=0.0, weight=w), Fn.cross_entropy(zs, y, weight=w))


def test_break_even_rate_of_mycnn():
    r = X.break_even_rate(155_744)                           # 60 mW · 4800 bit / (155 744 · 0.6 nJ)
    assert np.isclose(r, 0.06 * 4800 / (155_744 * 0.6e-9)) and 3.0e6 < r < 3.1e6




def test_distill_with_alpha_zero_is_run():
    _setup()
    r = E.run("alone", model=MyCNN, epochs=2, scaling="standard", augment="rotate", width=(4, 8, 8), hidden=8)
    teacher = MyCNN().eval()
    st = X.distill(teacher, MyCNN, T=4.0, alpha=0.0, epochs=2, width=(4, 8, 8), hidden=8)
    assert all(torch.equal(a, b) for a, b in zip(r.parameters(), st.parameters()))
    E.reset()


def test_distill_does_not_change_the_teacher():
    _setup()
    torch.manual_seed(1)
    teacher = MyCNN().eval()
    before = [p.detach().clone() for p in teacher.parameters()]
    X.distill(teacher, MyCNN, T=2.0, alpha=0.8, epochs=1, width=(4, 8, 8), hidden=8)
    assert all(torch.equal(a, b) for a, b in zip(before, teacher.parameters()))
    E.reset()
