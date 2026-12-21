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


def test_register_scaling_fits_on_training_only_and_is_used_by_run():
    from iomtlab import experiments_nn as E
    seen = []

    def minmax(x_train):
        seen.append(x_train.shape[0])
        lo = x_train.amin(dim=(0, 2), keepdim=True)
        hi = x_train.amax(dim=(0, 2), keepdim=True)
        return lambda x: (x - lo) / (hi - lo)

    W, tr, va, te = _windows()
    try:
        E.reset(); E.setup(W, tr, va, te)
        E.register_scaling("minmax", minmax)
        assert seen == [int(tr.sum())]
        x = E.D["inputs"]["minmax"][E.D["train"]]
        assert torch.isclose(x.amin(), torch.tensor(0.0)) and torch.isclose(x.amax(), torch.tensor(1.0))
        E.run("m", epochs=1, width=(4, 8, 8), scaling="minmax", augment="rotate")
        assert E.log.loc["m", "input"] == "minmax + rotate"
        std = E.D["inputs"]["standard"][E.D["train"]]
        assert torch.allclose(std.mean(dim=(0, 2)), torch.zeros(6), atol=1e-5)
        with pytest.raises(ValueError):
            E.register_scaling("standard", minmax)
        with pytest.raises(ValueError):
            E.run("n", epochs=1, scaling="nonexistent")
    finally:
        E.SCALINGS.pop("minmax", None); E.reset()


def test_register_block_adds_columns_to_extract():
    from iomtlab import features as F
    X = np.random.default_rng(1).normal(size=(10, 50, 6)).astype(np.float32)

    def peak(X):
        return np.abs(X).max(axis=1), [f"peak_{c}" for c in range(X.shape[2])]

    try:
        F.register_block("peak", peak)
        v, names = F.extract(X, blocks=("amplitude", "peak"))
        assert v.shape[1] == len(names) and names[-6:] == [f"peak_{c}" for c in range(6)]
        with pytest.raises(ValueError):
            F.register_block("amplitude", peak)
    finally:
        F.BLOCKS.pop("peak", None)


def test_setup_warns_about_samples_above_the_full_scale(capsys):
    from iomtlab import experiments_nn as E
    from iomtlab.spec import active
    W, tr, va, te = _windows()
    fs = np.asarray(active().scale(), dtype=np.float32)
    W["X"] = np.clip(W["X"], -0.5, 0.5) * fs                    # all within the full scale
    assert E.clipped_share(W["X"]) == {}
    W["X"][0, :, 0] = 2 * fs[0]                                  # one window of channel 0 above it
    share = E.clipped_share(W["X"])
    assert list(share) == [active().channels[0]] and share[active().channels[0]] == pytest.approx(1 / 150)
    E.reset(); E.setup(W, tr, va, te)
    assert "warning: samples above FULL_SCALE" in capsys.readouterr().out
    E.reset()


def test_run_without_scaling_uses_full_scale():
    from iomtlab import experiments_nn as E
    W, tr, va, te = _windows()
    E.reset(); E.setup(W, tr, va, te)
    E.run("a", epochs=1, width=(4, 8, 8))
    assert E.SETTINGS["a"][1]["scaling"] == "full scale" and E.log.loc["a", "input"] == "full scale"
    E.reset()


def test_without_full_scale_the_input_stays_in_physical_units_and_standard_is_the_default():
    from iomtlab import experiments_nn as E, spec
    from iomtlab.train import to_input
    W, tr, va, te = _windows()
    W["X"] = W["X"] * 50                                          # well above any full scale
    with spec.using(spec.TUG.with_(name="project", full_scale=None)):
        x = to_input(W["X"])
        assert torch.allclose(x, torch.from_numpy(W["X"]).permute(0, 2, 1))   # no division, no clipping
        assert E.clipped_share(W["X"]) == {}
        E.reset(); E.setup(W, tr, va, te)
        E.run("a", epochs=1, width=(4, 8, 8), augment=("rotate", "jitter"))
        assert E.SETTINGS["a"][1]["scaling"] == "standard"
        with pytest.raises(ValueError, match="FULL_SCALE"):
            E.run("b", epochs=1, scaling="full scale")
        E.reset()


def test_prune_retrains_on_the_scaling_of_the_network():
    from iomtlab import experiments_nn as E, experiments_edge as X
    W, tr, va, te = _windows()
    E.reset(); E.setup(W, tr, va, te)
    m = E.run("a", epochs=1, width=(4, 8, 8), scaling="standard")
    p = X.prune(m, 0.5, epochs=1)
    w = p.conv1.weight
    assert (w == 0).float().mean() >= 0.45                         # the mask survives the retraining
    with pytest.raises(ValueError):
        X.prune(m, 0.5, scaling="nonexistent")
    E.reset()
