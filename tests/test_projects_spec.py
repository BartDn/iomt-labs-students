"""The tools of Labs 3-5 on a dataset that is not TUG: 1 channel, 3 classes, 40 samples, no triads."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labs"))
from templates import MyCNN                                     # noqa: E402
from iomtlab import experiments as L3                           # noqa: E402
from iomtlab import experiments_nn as E                         # noqa: E402
from iomtlab import experiments_edge as X                       # noqa: E402
from iomtlab.features import extract                            # noqa: E402
from iomtlab.spec import DatasetSpec, active, using             # noqa: E402

ONE = DatasetSpec(name="one", channels=("s",), classes=("a", "b", "c"), fs_hz=20.0, window=40, step=20,
                  full_scale=(4.0,), sample_bits=12)


class ProjectCNN(MyCNN):
    """MyCNN with the channels, classes and samples of the active dataset, as in the project guide."""
    def __init__(self, **parameters):
        S = active()
        super().__init__(**{"channels": S.n_channels, "classes": S.n_classes, "T": S.window, **parameters})


def _windows():
    rng = np.random.default_rng(0)
    y = np.arange(120) % 3
    t = np.arange(40) / 20.0
    X = np.stack([np.sin(2 * np.pi * (1 + k) * t + rng.uniform(0, 6)) + 0.3 * rng.normal(size=40) for k in y])
    sub = np.array([f"p{i % 6}" for i in range(120)], dtype=object)
    return {"X": X[:, :, None].astype(np.float32), "y": y, "subject": sub}


def _masks(sub):
    s = sub.astype(str)
    te, va = np.isin(s, ["p0"]), np.isin(s, ["p1"])
    return ~te & ~va, va, te


def test_lab3_tools_use_the_classes_of_the_dataset():
    with using(ONE):
        W = _windows()
        F, names = extract(W["X"], blocks=("amplitude", "dispersion", "dynamics", "norm"))
        L3.reset()
        L3.setup(F, W["y"], W["subject"], names, *_masks(W["subject"]))
        L3.run("tree", model="tree", max_depth=2)
        assert L3.log.loc["tree", "worst class"] in ("a", "b", "c")
        assert L3.class_names() == ["a", "b", "c"]
        L3.reset()


def test_lab4_tools_use_the_classes_of_the_dataset():
    with using(ONE):
        W = _windows()
        E.reset(); E.setup(W, *_masks(W["subject"]))
        m = E.run("net", model=ProjectCNN, epochs=1, scaling="standard", augment="scale")
        assert len(E.macro_f1(m, E.D["val"], {"scaling": "standard"})) == 3
        assert E.log.loc["net", "worst class"] in ("a", "b", "c")
        E.run("forest", model="forest", n_estimators=5)
        assert E.log.loc["forest", "input"] == f"{E.features().shape[1]} features"
        with pytest.raises(ValueError, match="triads"):
            E.run("rotate", model=ProjectCNN, epochs=1, augment="rotate")
        E.reset()


def test_rotate_turns_every_triad_of_the_spec():
    two = DatasetSpec(name="two", channels=tuple("abcdefg"), classes=("x", "y"), fs_hz=10.0, window=16, step=8,
                      full_scale=(1.0,) * 7, triads=((0, 1, 2), (4, 5, 6)), triad_names=("p", "q"))
    with using(two):
        torch.manual_seed(0)
        xb = torch.ones(64, 7, 16)
        out = E.augment_batch(xb, ("rotate",))
        assert torch.equal(out[:, 3], xb[:, 3])                            # channel 3 is in no triad
        assert torch.equal(out[:, 0:3, 0], out[:, 4:7, 0])                 # the same turn for both triads
        assert set(out[:, 0:3, 0].prod(1).tolist()) == {1.0}              # a turn flips two signs or none


def test_lab5_tools_use_the_dataset():
    with using(ONE):
        W = _windows()
        E.reset(); X.TECHNIQUE.clear(); E.setup(W, *_masks(W["subject"]))
        teacher = E.run("teacher", model=ProjectCNN, epochs=1, scaling="standard").eval()
        early = X.EarlyExit(teacher)
        assert early.heads[0][-1].out_features == 3
        early = X.train_exits(early, epochs=1, augment=("scale",))
        sh = X.exit_shares(early)
        assert list(sh["per phase"].index) == ["a", "b", "c"]
        st = X.distill(teacher, ProjectCNN, T=4.0, alpha=0.5, epochs=1, augment=("scale",), width=(4, 8, 8), hidden=8)
        assert X.add_row("student", st, "distillation", source="standard + scale")["worst class"] in ("a", "b", "c")
        assert np.isclose(X.break_even_rate(1000), 0.06 * ONE.window_bits / (1000 * 0.6e-9))
        E.reset()
