"""Le 48 feature di A2 già usate con RF48, nell'ordine canale × feature."""

import numpy as np
from scipy import signal

from iomtlab import config


FEATURES = ("RMS", "MAV", "WL", "ZC", "MNF", "MDF")
FEATURE_NAMES = [f"{channel}_{feature}" for channel in config.SENSOR_CHANNELS for feature in FEATURES]


def estrai_feature(finestre, fs=config.TARGET_HZ, soglia_zc=0.0):
    """Port di estrai_feature del progetto. Usa il segnale A2 in float64."""
    x = np.asarray(finestre, dtype=float)
    if x.ndim != 3 or x.shape[0] == 0 or x.shape[1] < 2 or x.shape[2] != config.N_CHANNELS:
        raise ValueError("Servono finestre × campioni × 8 canali.")
    if not np.isfinite(x).all() or fs <= 0 or soglia_zc < 0:
        raise ValueError("Valori non finiti o parametri non validi.")
    rms = np.sqrt(np.mean(x**2, axis=1))
    mav = np.mean(np.abs(x), axis=1)
    dx = np.diff(x, axis=1)
    wl = np.sum(np.abs(dx), axis=1)
    opposti = ((x[:, :-1] < 0) & (x[:, 1:] > 0)) | ((x[:, :-1] > 0) & (x[:, 1:] < 0))
    zc = np.sum(opposti & (np.abs(dx) >= soglia_zc), axis=1)
    f, psd = signal.periodogram(x, fs=fs, window="hann", nfft=x.shape[1],
                                detrend="constant", return_onesided=True, scaling="density", axis=1)
    totale = psd.sum(axis=1)
    degeneri = (np.ptp(x, axis=1) == 0) | (totale <= 0)
    mnf = np.full_like(totale, np.nan)
    np.divide(np.sum(psd * f[None, :, None], axis=1), totale, out=mnf, where=~degeneri)
    indici = np.argmax(np.cumsum(psd, axis=1) >= totale[:, None, :] / 2, axis=1)
    mdf = f[indici]
    mdf[degeneri] = np.nan
    feature = np.stack([rms, mav, wl, zc, mnf, mdf], axis=2).reshape(len(x), -1)
    return feature, degeneri
