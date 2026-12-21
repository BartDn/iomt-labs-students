"""The active dataset: a DatasetSpec built from config.py at import, returned by active().

Models, train.to_input, features, cuts, costs, metrics and figures read channels, classes, window,
full scale and work/ from active(). signal.build_windows and the loading functions read the TUG
files only: a project has its own loader. use() and using() swap the active dataset (tests).
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

__all__ = ["DatasetSpec", "TUG", "use", "active", "using", "short_label"]


@dataclass(frozen=True)
class DatasetSpec:
    """A dataset of windows (W, T, C), one class per window.

    name        identifier for messages and file names
    channels    channel names, in the order of the last axis of X
    classes     class names; a label is the index
    fs_hz       sampling rate, Hz
    window      samples per window (T); step: samples between window starts
    full_scale  None (projects): the network input stays in physical units. Or the full scale per
                channel, {device: tuple} for more devices: the input is then X / full_scale clipped to
                [-1, 1] (TUG, Lab 4)
    units       unit per channel (figure axes)
    sample_bits bits per raw sample on the node
    triads      channel indices of three-axis sensors (norm features, rotate); () if none
    triad_names name per triad (feature names)
    short       short channel names for features (default: channels)
    class_short short class names for figures (default: classes)
    work_dir    folder of windows.npz, split.json, models/, curve.json
    device      key of full_scale when it is a dict
    source      reference, licence, version
    """
    name: str
    channels: tuple
    classes: tuple
    fs_hz: float
    window: int
    step: int
    full_scale: object = None
    units: tuple = ()
    sample_bits: int = 16
    triads: tuple = ()
    triad_names: tuple = ()
    short: tuple = ()
    class_short: tuple = ()
    work_dir: object = None
    device: str = ""
    source: str = ""
    extra: dict = field(default_factory=dict)

    # ── derived ──────────────────────────────────────────────────────────
    @property
    def n_channels(self) -> int:
        return len(self.channels)

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    @property
    def window_s(self) -> float:
        """Duration of a window, s."""
        return self.window / self.fs_hz

    @property
    def window_bits(self) -> int:
        """Bits of one raw window on the node."""
        return self.window * self.n_channels * self.sample_bits

    @property
    def class_bits(self) -> int:
        """Bits to send one class: ceil(log2(K)), at least 1."""
        return max(1, int(math.ceil(math.log2(self.n_classes))))

    def scale(self, device: str | None = None) -> tuple:
        """The full scale of each channel, for device if full_scale is a dict; 1 per channel if it is None."""
        fs = self.full_scale
        if fs is None:
            return (1.0,) * self.n_channels
        if isinstance(fs, dict):
            fs = fs[device or self.device]
        return tuple(float(v) for v in fs)

    def short_names(self) -> list:
        return list(self.short or self.channels)

    def class_names(self) -> list:
        return list(self.class_short or self.classes)

    def work(self) -> Path:
        """The work folder, created if missing; relative to the repository root."""
        from iomtlab.config import REPO_ROOT
        p = Path(self.work_dir) if self.work_dir else REPO_ROOT / "work"
        if not p.is_absolute():
            p = REPO_ROOT / p
        p.mkdir(parents=True, exist_ok=True)
        return p

    def with_(self, **kw) -> "DatasetSpec":
        """A copy with some fields changed: spec.with_(window=100, step=50)."""
        return replace(self, **kw)

    def check(self) -> "DatasetSpec":
        """Raise ValueError if the description is inconsistent; return self."""
        C = self.n_channels
        if C < 1 or self.n_classes < 2:
            raise ValueError("servono almeno un canale e due classi")
        if self.window < 8:
            raise ValueError("la rete di esempio ha tre pooling: servono almeno 8 campioni")
        if not 0 < self.step <= self.window:
            raise ValueError("il passo deve essere fra 1 e la finestra")
        fs = self.full_scale.values() if isinstance(self.full_scale, dict) else [self.full_scale]
        for f in (f for f in fs if f is not None):
            if len(f) != C or min(f) <= 0:
                raise ValueError(f"full_scale: servono {C} valori positivi, uno per canale")
        for name, t in (("units", self.units), ("short", self.short)):
            if t and len(t) != C:
                raise ValueError(f"{name}: servono {C} valori, uno per canale")
        if self.class_short and len(self.class_short) != self.n_classes:
            raise ValueError("class_short: un nome per classe")
        if len(self.triad_names) != len(self.triads):
            raise ValueError("triad_names: un nome per terna")
        for t in self.triads:
            if len(t) != 3 or not all(0 <= i < C for i in t):
                raise ValueError(f"terna {t}: tre indici di canale fra 0 e {C - 1}")
        return self


def _tug() -> DatasetSpec:
    """The DatasetSpec of config.py."""
    from iomtlab import config as c
    full = getattr(c, "FULL_SCALE", None)
    by_dev = None if full is None else {d: tuple(v[k] for k in c.CHANNEL_SCALE) for d, v in full.items()}
    return DatasetSpec(
        name=c.DATASET_NAME, channels=tuple(c.SENSOR_CHANNELS), classes=tuple(c.LABEL_NAMES),
        fs_hz=c.TARGET_HZ, window=c.WINDOW_SIZE, step=c.WINDOW_SHIFT, full_scale=by_dev, device=getattr(c, "DEVICE", ""),
        units=tuple(c.CHANNEL_UNITS), sample_bits=c.SAMPLE_BITS,
        triads=tuple(tuple(t) for t in c.TRIADS), triad_names=tuple(c.TRIAD_NAMES),
        short=tuple(c.CHANNEL_SHORT), class_short=tuple(c.CLASS_SHORT),
        work_dir=None, source=c.DATASET_SOURCE)


#: The dataset of config.py (TUG in the labs; the name stays the same in a fork).
TUG = _tug().check()
_ACTIVE = [TUG]


def use(spec: DatasetSpec | None) -> DatasetSpec:
    """Make spec the active dataset (None: back to config.py); return it after check()."""
    _ACTIVE[0] = (spec or TUG).check()
    return _ACTIVE[0]


def active() -> DatasetSpec:
    """The active dataset: the one of config.py unless use() changed it."""
    return _ACTIVE[0]


def short_label(name: str) -> str:
    """class_short of name in the active dataset, else name."""
    S = active()
    m = dict(zip(S.classes, S.class_names()))
    return m.get(str(name), str(name))


@contextlib.contextmanager
def using(spec: DatasetSpec):
    """with using(spec): spec is active inside the block only."""
    old = _ACTIVE[0]
    use(spec)
    try:
        yield spec
    finally:
        _ACTIVE[0] = old
