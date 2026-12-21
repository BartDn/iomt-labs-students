"""ParkinSenseDB course CSV to A2 windows in physical units (mV)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from iomtlab import config
from iomtlab.signal.windowing import make_windows
from feature_semg import FEATURE_NAMES, estrai_feature


KEYS = ["ID", "Test", "Gait"]
CSV_NAME = "entire_dataset_raw.csv"


def iter_recordings(path: Path, chunksize: int = 100_000):
    """Stream one complete acquisition at a time, even across CSV chunks."""
    numeric = ["Time", *config.SENSOR_CHANNELS]
    metadata = [*KEYS, "Status"]
    dtypes = dict.fromkeys(numeric, "float64") | dict.fromkeys(metadata, "string")
    active, pieces, seen = None, [], set()
    with pd.read_csv(path, usecols=list(dtypes), dtype=dtypes, chunksize=chunksize) as reader:
        for chunk in reader:
            if chunk[metadata].isna().any().any():
                raise ValueError("Il CSV contiene metadati mancanti.")
            keys = chunk[KEYS].to_numpy(dtype=str)
            starts = np.r_[0, np.flatnonzero(np.any(keys[1:] != keys[:-1], axis=1)) + 1]
            ends = np.r_[starts[1:], len(chunk)]
            for start, end in zip(starts, ends):
                group = tuple(keys[start])
                if group != active:
                    if active is not None:
                        yield active, pd.concat(pieces, ignore_index=True)
                    if group in seen:
                        raise ValueError(f"Acquisizione non contigua {group}")
                    seen.add(group)
                    active, pieces = group, []
                pieces.append(chunk.iloc[start:end].copy())
    if pieces:
        yield active, pd.concat(pieces, ignore_index=True)


def iter_window_batches(path: Path, *, with_features: bool = False):
    """Use the historical A2 filter, then the official course windowing routine."""
    sos = signal.butter(config.A2_BUTTERWORTH_ORDER, config.A2_BANDPASS_HZ,
                        btype="bandpass", fs=config.TARGET_HZ, output="sos")
    steady = signal.sosfilt_zi(sos)[:, :, None]
    label_by_subject = {}
    for (subject, test, gait), recording in iter_recordings(path):
        times = recording.Time.to_numpy()
        raw = recording[config.SENSOR_CHANNELS].to_numpy(dtype=np.float64)
        statuses = recording.Status.unique()
        if (len(statuses) != 1 or statuses[0] not in config.LABEL_MAP
                or not np.isfinite(raw).all() or not np.isfinite(times).all()
                or not np.allclose(np.diff(times), 1 / config.TARGET_HZ, rtol=0, atol=1e-8)):
            raise ValueError(f"Segnale, timestamp o etichetta non validi: {subject}, {test}, {gait}")
        status = str(statuses[0])
        if label_by_subject.setdefault(subject, status) != status:
            raise ValueError(f"Etichette incoerenti per il soggetto {subject}")
        filtered = signal.sosfilt(sos, raw, axis=0, zi=steady * raw[0])[0]
        samples = filtered[config.A2_WARMUP_SAMPLES:]
        sample_labels = np.full(len(samples), config.LABEL_MAP[status], dtype=np.int64)
        windows, labels, purity = make_windows(samples, sample_labels, config.WINDOW_SIZE, config.WINDOW_SHIFT)
        starts = config.A2_WARMUP_SAMPLES + config.WINDOW_SHIFT * np.arange(len(windows))
        metadata = pd.DataFrame(dict(ID=subject, Test=test, Gait=gait, start=starts, Status=status))
        batch = dict(X=windows, y=labels, subject=np.full(len(windows), subject), purity=purity)
        if with_features:
            if len(starts):
                # RF48 uses the float64 values, before the course loader casts the CNN input to float32.
                exact = np.stack([filtered[start:start + config.WINDOW_SIZE] for start in starts])
                values, degenerate = estrai_feature(exact)
                if degenerate.any():
                    raise ValueError(f"Spettro degenere dopo A2: {subject}, {test}, {gait}")
                batch["features"] = values.astype(np.float32)
            else:
                batch["features"] = np.empty((0, len(FEATURE_NAMES)), dtype=np.float32)
        yield batch, metadata


def load_with_metadata(path: Path | None = None, *, with_features: bool = False):
    """Return the course window dictionary and the aligned acquisition keys."""
    path = Path(path) if path is not None else config.DATA_DIR / CSV_NAME
    count = config.N_REFERENCE_WINDOWS
    windows = dict(X=np.empty((count, config.WINDOW_SIZE, config.N_CHANNELS), dtype=np.float32),
                   y=np.empty(count, dtype=np.int64), purity=np.empty(count, dtype=np.float32))
    if with_features:
        windows["features"] = np.empty((count, len(FEATURE_NAMES)), dtype=np.float32)
    metadata = []
    start = 0
    for batch, keys in iter_window_batches(path, with_features=with_features):
        stop = start + len(keys)
        if stop > count:
            raise ValueError("Il CSV contiene più finestre del riferimento A2.")
        for key in windows:
            windows[key][start:stop] = batch[key]
        metadata.append(keys)
        start = stop
    if start != count:
        raise ValueError(f"Trovate {start} finestre; attese {count} per la configurazione A2.")
    metadata = pd.concat(metadata, ignore_index=True)
    windows["subject"] = metadata.ID.to_numpy(dtype=str)
    if set(windows["subject"]) != set(config.ALL_SUBJECTS) or metadata.duplicated([*KEYS, "start"]).any():
        raise ValueError("I soggetti o le finestre non corrispondono alla coorte di riferimento.")
    return windows, metadata


def load():
    """Course contract: X (W, T, C) float32, y int64, subject str, purity float32."""
    return load_with_metadata()[0]
