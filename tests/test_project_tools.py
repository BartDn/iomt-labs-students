"""Project tools of experiments_nn: register_augment, grid, test_by_group (leave one group out)."""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest
import torch


def _windows():
    rng = np.random.default_rng(0)
    W = {"X": rng.normal(size=(150, 50, 6)).astype(np.float32), "y": np.arange(150) % 5,
         "subject": np.array([f"s{i % 6:02d}" for i in range(150)], dtype=object)}
    sub = W["subject"].astype(str)
    te, va = np.isin(sub, ["s00"]), np.isin(sub, ["s01"])
    return W, ~te & ~va, va, te


def test_register_augment_is_applied_to_training_batches_only():
    from iomtlab import experiments_nn as E
    calls = []

    def flip(xb):
        calls.append(xb.shape)
        return -xb

    E.register_augment("flip", flip)
    try:
        xb = torch.ones(4, 6, 50)
        assert torch.equal(E.augment_batch(xb, ("flip",)), -xb)
        W, tr, va, te = _windows()
        E.reset(); E.setup(W, tr, va, te)
        E.run("a", epochs=1, width=(4, 8, 8), augment=("rotate", "flip"))
        assert calls and all(s[1:] == (6, 50) for s in calls)
        with pytest.raises(ValueError):
            E.run("b", epochs=1, augment="nonexistent")
        with pytest.raises(ValueError):
            E.register_augment("rotate", flip)
    finally:
        E.EXTRA_AUGMENT.pop("flip", None); E.reset()


def test_grid_runs_every_combination_and_keeps_rows_that_fit():
    from iomtlab import experiments_nn as E
    W, tr, va, te = _windows()
    E.reset(); E.setup(W, tr, va, te)
    best = E.grid("g", {"width": [(4, 8, 8), (8, 8, 8)], "augment": [(), "rotate"]}, epochs=1)
    assert len([n for n in E.log.index if n.startswith("g: ")]) == 4
    assert list(best["F1 validation"]) == sorted(best["F1 validation"], reverse=True)
    E.reset()


def test_test_by_group_scores_every_group_and_leaves_the_session_unchanged():
    from iomtlab import experiments_nn as E
    W, tr, va, te = _windows()
    E.reset(); E.setup(W, tr, va, te)
    E.run("a", epochs=1, width=(4, 8, 8), scaling="standard")
    before = {k: E.D[k] for k in ("train", "val", "test", "mean", "std")}
    folds = [["s00", "s01"], ["s02", "s03"], ["s04", "s05"]]
    t = E.test_by_group("a", folds)
    assert list(t.index) == [1, 2, 3] and t["windows"].sum() == 150
    assert all(E.D[k] is v for k, v in before.items()) and not E.FINAL and list(E.log.index) == ["a"]
    E.reset()
