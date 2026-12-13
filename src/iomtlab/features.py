"""Hand-crafted features (Labs 2, 3). Each block takes windows X (W, T, C) in physical units and returns
(features (W, F), names)."""

from __future__ import annotations

import numpy as np

from iomtlab.config import TARGET_HZ

#: TUG bands, Hz.
BANDS = ((0.0, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 25.0))   # spectral() reads config.SPECTRAL_BANDS

#: Axis pairs for the correlation.
AXIS_PAIRS = ((0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5))


def _channel_names(n_ch: int) -> list[str]:
    """Short names of the n_ch channels; c0, c1, ... if n_ch differs from the dataset."""
    from iomtlab.spec import active
    ch = active().short_names()
    return ch[:n_ch] if len(ch) >= n_ch else [f"c{i}" for i in range(n_ch)]


def _names(prefix: str, n_ch: int) -> list[str]:
    """Feature names prefix_ax, prefix_ay, ... for the first n_ch channels."""
    return [f"{prefix}_{c}" for c in _channel_names(n_ch)]


def amplitude(X: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Level and orientation: mean, min, max, RMS per channel."""
    f = [X.mean(1), X.min(1), X.max(1), np.sqrt((X ** 2).mean(1))]
    names = sum([_names(p, X.shape[2]) for p in ("mean", "min", "max", "rms")], [])
    return np.concatenate(f, 1), names


def dispersion(X: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """How much the signal moves: standard deviation (ddof=0) and interquartile range."""
    iqr = np.percentile(X, 75, axis=1) - np.percentile(X, 25, axis=1)
    names = sum([_names(p, X.shape[2]) for p in ("std", "iqr")], [])
    return np.concatenate([X.std(1), iqr], 1), names


def dynamics(X: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """How fast the signal changes: mean |difference| of consecutive samples (per sample), and zero-crossing
    rate around the mean."""
    jerk = np.abs(np.diff(X, axis=1)).mean(1)
    c = X - X.mean(1, keepdims=True)
    zcr = (np.diff(np.sign(c), axis=1) != 0).mean(1)
    names = sum([_names(p, X.shape[2]) for p in ("jerk", "zcr")], [])
    return np.concatenate([jerk, zcr], 1), names


def spectral(X: np.ndarray, fs: float | None = None,
             bands=None) -> tuple[np.ndarray, list[str]]:
    """Dominant frequency (Hz), spectral entropy, band energies; mean removed and Hann window before the FFT."""
    if fs is None:
        from iomtlab.spec import active
        fs = active().fs_hz
    if bands is None:
        from iomtlab import config
        bands = [tuple(b) for b in config.SPECTRAL_BANDS]
    T = X.shape[1]
    w = np.hanning(T)[None, :, None]
    S = np.abs(np.fft.rfft((X - X.mean(1, keepdims=True)) * w, axis=1)) ** 2
    f = np.fft.rfftfreq(T, 1.0 / fs)
    P = S / (S.sum(1, keepdims=True) + 1e-12)   # spectrum as a distribution
    out = [f[S.argmax(1)], -(P * np.log(P + 1e-12)).sum(1)]
    names = sum([_names(p, X.shape[2]) for p in ("fdom", "sent")], [])
    for lo, hi in bands:
        m = (f >= lo) & (f < hi)
        out.append(S[:, m, :].sum(1))        # band [lo, hi)
        names += _names(f"b{lo:g}_{hi:g}", X.shape[2])
    return np.concatenate(out, 1), names


def cross_axis(X: np.ndarray, pairs=None) -> tuple[np.ndarray, list[str]]:
    """Pearson correlation between pairs of axes; default: the pairs inside each triad (none without triads)."""
    from iomtlab.spec import active
    if pairs is None:
        pairs = [(t[i], t[j]) for t in active().triads for i, j in ((0, 1), (0, 2), (1, 2))]
    lab = _channel_names(X.shape[2])
    if not pairs:
        return np.zeros((len(X), 0)), []
    cols, names = [], []
    for a, b in pairs:
        xa, xb = X[:, :, a], X[:, :, b]
        num = ((xa - xa.mean(1, keepdims=True))
               * (xb - xb.mean(1, keepdims=True))).mean(1)
        cols.append((num / (xa.std(1) * xb.std(1) + 1e-12))[:, None])
        names.append(f"corr_{lab[a]}{lab[b]}")
    return np.concatenate(cols, 1), names


def norm(X: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Mean and std of the norm of each triad: independent of the device orientation (block 1.1, §4).
    The accelerometer norm includes gravity. None without triads."""
    from iomtlab.spec import active
    S = active()
    f, names = [], []
    for t, nm in zip(S.triads, S.triad_names):
        v = np.linalg.norm(X[:, :, list(t)], axis=2)
        f += [v.mean(1), v.std(1)]
        names += [f"mean_{nm}norm", f"std_{nm}norm"]
    if not f:
        return np.zeros((len(X), 0)), []
    return np.stack(f, 1), names


def sma(X: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Signal magnitude area of each triad: mean of |x| + |y| + |z| (Lab 3 exercise; not in BLOCKS)."""
    from iomtlab.spec import active
    sp = active()
    f, names = [], []
    for tri, nm in zip(sp.triads, sp.triad_names):
        f.append(np.abs(X[:, :, list(tri)]).sum(2).mean(1))
        names.append(f"sma_{nm}")
    if not f:
        return np.zeros((len(X), 0)), []
    return np.stack(f, 1), names


#: name -> block function.
BLOCKS = {
    "amplitude": amplitude,
    "dispersion": dispersion,
    "dynamics": dynamics,
    "cross_axis": cross_axis,
    "norm": norm,
    "spectral": spectral,
}


def register_block(name: str, fn) -> None:
    """Add a block: fn(X (W, T, C)) -> (values (W, k), unique names); then extract(X, blocks=(..., name))."""
    if name in BLOCKS:
        raise ValueError(f"{name!r} is already a block: {list(BLOCKS)}")
    BLOCKS[name] = fn


def extract(X: np.ndarray, blocks=("amplitude", "dispersion"),
            fs: float | None = None) -> tuple[np.ndarray, list[str]]:
    """The requested blocks of X (W, T, C): (features (W, F), names), NaN as 0. Default: amplitude, dispersion."""
    cols, names = [], []
    for b in blocks:
        if b not in BLOCKS:
            raise ValueError(f"blocco sconosciuto: {b}; disponibili {list(BLOCKS)}")
        fn = BLOCKS[b]
        v, nm = fn(X, fs) if b == "spectral" else fn(X)
        cols.append(v)
        names += nm
    return np.nan_to_num(np.concatenate(cols, 1)), names
