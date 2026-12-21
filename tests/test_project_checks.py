"""Patch 04: features and Lab 5 tools on datasets without triads, check_fork."""
import numpy as np


def test_family_of_knows_bands_and_unknown_prefixes():
    from iomtlab.experiments import family_of
    assert family_of("mean_ax") == "amplitude" and family_of("mean_anorm") == "norm"
    assert family_of("b10_25_gz") == "spectral" and family_of("b20_450_emg1") == "spectral"
    assert family_of("mav_emg1") == "other"


def test_spectral_reads_the_bands_of_config(monkeypatch):
    from iomtlab import config, features
    X = np.random.default_rng(0).normal(size=(4, 50, 6))
    _, names = features.spectral(X, fs=50.0)
    assert [n for n in names if n.startswith("b")][0] == "b0_2_ax"
    monkeypatch.setattr(config, "SPECTRAL_BANDS", [(1.0, 3.0)])
    _, names = features.spectral(X, fs=50.0)
    assert [n for n in names if n.startswith("b")] == [f"b1_3_{c}" for c in ("ax", "ay", "az", "gx", "gy", "gz")]


def test_default_augment_follows_the_triads(monkeypatch):
    from iomtlab import experiments_edge as ee
    from iomtlab import spec
    assert ee._default_augment(None) == ("rotate",)            # TUG has triads
    assert ee._default_augment("jitter") == ("jitter",)
    no_triads = spec.active().__class__(**{**spec.active().__dict__, "triads": (), "triad_names": ()})
    monkeypatch.setattr(ee, "active", lambda: no_triads)
    assert ee._default_augment(None) == ()


def test_check_fork_flags_what_is_missing(tmp_path, monkeypatch):
    from iomtlab import checks, config
    assert checks.check_fork(tmp_path) is False                 # the course itself: DATASET_NAME is tug
    (tmp_path / "project").mkdir()
    (tmp_path / "project" / "models.py").write_text(
        "import torch.nn as nn\n"
        "class A(nn.Module):\n    '''Smith et al., Sensors 2020, section 3.'''\n"
        "class B(nn.Module):\n    '''Doe et al., IJCAI 2016, Table 1.'''\n")
    monkeypatch.setattr(config, "DATASET_NAME", "alfa")
    t = checks._templates(tmp_path / "project" / "models.py")
    assert [n for n, _ in t] == ["A", "B"]
    assert checks.check_fork(tmp_path) is False                 # still no work/windows.npz
    monkeypatch.setattr(config, "CONFIG_SOURCES", {})
    assert checks.check_fork(tmp_path) is False


def test_pareto_front_ignores_rows_without_the_cost():
    import pandas as pd
    from iomtlab.experiments_edge import pareto_front
    t = pd.DataFrame({"MACs": [1e5, 2e5, float("nan")], "F1 validation": [0.8, 0.9, 0.95]}, index=["a", "b", "forest"])
    assert pareto_front(t, x="MACs") == ["a", "b"]


def test_check_fork_flags_data_above_the_full_scale(tmp_path, capsys):
    from iomtlab import checks, config
    (tmp_path / "work").mkdir()
    fs = config.FULL_SCALE[config.DEVICE][config.CHANNEL_SCALE[0]]
    X = np.zeros((4, config.WINDOW_SIZE, len(config.SENSOR_CHANNELS)), dtype=np.float32)
    np.savez(tmp_path / "work" / "windows.npz", X=X, y=np.zeros(4, int), subject=np.array(["a"] * 4))
    checks.check_fork(tmp_path)
    assert "largest |value| below FULL_SCALE" in capsys.readouterr().out
    X[0, 0, 0] = 2 * fs
    np.savez(tmp_path / "work" / "windows.npz", X=X, y=np.zeros(4, int), subject=np.array(["a"] * 4))
    checks.check_fork(tmp_path)
    assert f"clipped in the network input: {config.SENSOR_CHANNELS[0]}" in capsys.readouterr().out


def test_check_fork_without_full_scale(tmp_path, monkeypatch, capsys):
    from iomtlab import checks, config
    monkeypatch.setattr(config, "FULL_SCALE", None)
    monkeypatch.setattr(config, "CONFIG_SOURCES", {k: "x" for k in checks.REQUIRED})
    checks.check_fork(tmp_path)
    out = capsys.readouterr().out
    assert "no source for" not in out and "one full scale per channel" not in out
