"""Spectra for block 1.1: resolution 1 / T_obs (zero padding does not change it), leakage and windows,
cost of a radix-2 FFT ((N/2) log2 N butterflies)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from iomtlab.config import TARGET_HZ


# ------------------------------------------------------------------ windows
WINDOWS = {
    "rect": np.ones,
    "hann": np.hanning,
    "hamming": np.hamming,
    "blackman": np.blackman,
}


@dataclass
class WindowProperties:
    """Coherent gain, equivalent noise bandwidth (bins), scalloping loss (dB, sinusoid halfway between bins)."""

    name: str
    coherent_gain: float
    enbw: float
    scalloping_loss_db: float


def window_properties(name: str, n: int = 1024) -> WindowProperties:
    """Coherent gain, ENBW (bins) and scalloping loss (dB) of WINDOWS[name] on n samples."""
    w = WINDOWS[name](n)
    cg = w.sum() / n
    enbw = n * (w ** 2).sum() / (w.sum() ** 2)
    # scalloping: response at half a bin against the bin centre
    k = np.arange(n)
    resp = np.abs(np.sum(w * np.exp(-2j * np.pi * 0.5 * k / n)))
    scallop = -20.0 * np.log10(resp / w.sum())
    return WindowProperties(name, float(cg), float(enbw), float(scallop))


# ------------------------------------------------------------------ spectrum
def rfft_magnitude(x: np.ndarray, fs: float = TARGET_HZ, window: str = "hann",
                   nfft: int | None = None, correct_gain: bool = True):
    """(freqs Hz, single-sided amplitude) of x at fs: mean removed, window, nfft zero padding; correct_gain:
    a sinusoid on a bin reads its amplitude."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    xw = (x - x.mean()) * WINDOWS[window](n)
    m = nfft or n                                  # zero padding
    X = np.fft.rfft(xw, n=m)
    mag = np.abs(X) * 2.0 / n
    if correct_gain:
        mag = mag / window_properties(window, n).coherent_gain
    return np.fft.rfftfreq(m, d=1.0 / fs), mag


# ------------------------------------------------------------------ cost
def fft_cost(n: int, real_input: bool = False) -> dict:
    """Real operations and float32 memory of an n-point radix-2 FFT (butterfly: 4 mult, 6 add)."""
    if n & (n - 1):
        raise ValueError("n deve essere una potenza di due")
    butterflies = (n // 2) * int(np.log2(n))
    mult, add = 4 * butterflies, 6 * butterflies
    if real_input:
        mult, add, butterflies = mult // 2, add // 2, butterflies // 2
    return {
        "n": n,
        "butterflies": butterflies,
        "real_mult": mult,
        "real_add": add,
        "total_ops": mult + add,
        "memory_bytes": 2 * n * 4 + (n // 2) * 2 * 4,
    }
