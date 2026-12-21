"""Course constants: paths, sampling, labels, subjects, energy. Every lab assumes these values."""

from __future__ import annotations

import os
from pathlib import Path


# --- paths -------------------------------------------------------------------
def _find_root() -> Path:
    """Repository root: $IOMTLAB_ROOT, else the first parent (of the working directory, then of the
    package) holding pyproject.toml and src/iomtlab, else the working directory."""
    env = os.environ.get("IOMTLAB_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for d in (start, *start.parents):
            if (d / "pyproject.toml").is_file() and (d / "src" / "iomtlab").is_dir():
                return d
    return Path.cwd()


REPO_ROOT = _find_root()
#: Local ParkinSenseDB course extract; $IOMTLAB_DATA_DIR overrides it.
DATA_DIR = Path(os.environ.get("IOMTLAB_DATA_DIR", REPO_ROOT / "data" / "parkinsense"))
#: Results of the deployed TUG system and the video reference (30 subjects), linked by
#: scripts/get_data.py --from; $IOMTLAB_TUG_DIR overrides it.
TUG_RESULTS_DIR = Path(os.environ.get("IOMTLAB_TUG_DIR",
                                      REPO_ROOT / "data" / "tug-results"))

# --- dataset and A2 preprocessing -------------------------------------------
TARGET_HZ = 1000.0
WINDOW_SIZE = 2000
WINDOW_SHIFT = 1000
A2_BANDPASS_HZ = (20.0, 450.0)
A2_BUTTERWORTH_ORDER = 4
A2_WARMUP_SAMPLES = 1000
N_REFERENCE_WINDOWS = 21712

SENSOR_CHANNELS = ["TAsx", "TAdx", "GMsx", "GMdx", "VMsx", "VMdx", "BFsx", "BFdx"]
N_CHANNELS = len(SENSOR_CHANNELS)
CHANNEL_UNITS = ["mV"] * N_CHANNELS
CHANNEL_SHORT = SENSOR_CHANNELS.copy()
FULL_SCALE = None
CHANNEL_SCALE = []
DEVICE = ""
SAMPLE_BITS = 32  # representation of the windows saved by the loader
TRIADS = []
TRIAD_NAMES = []
SPECTRAL_BANDS = [(0.0, TARGET_HZ / 2)]

LABEL_NAMES = ["control", "PD"]
LABEL_MAP = {name: i for i, name in enumerate(LABEL_NAMES)}
N_CLASSES = len(LABEL_NAMES)
CLASS_SHORT = LABEL_NAMES.copy()
TRANSIENT_LABELS = []
ALL_SUBJECTS = [str(i) for i in range(1, 55) if i != 5]
SUBJECT_ORIENTATIONS = {}

DATASET_NAME = "parkinsense_semg"
DATASET_SOURCE = "Estratto sEMG distribuito per il corso; origine ParkinSenseDB, DOI 10.17632/brpx8jwsh7.2"

CONFIG_SOURCES = {
    "TARGET_HZ": "README del dataset sEMG, 1.000 Hz, verificato con i timestamp del CSV",
    "WINDOW_SIZE": "Scelta del progetto: 2 s entro il massimo richiesto dal docente",
    "WINDOW_SHIFT": "Overlap 50% richiesto dal docente: passo di 1 s",
    "SENSOR_CHANNELS": "README del dataset e intestazione del CSV: quattro coppie di canali sEMG",
    "FULL_SCALE": "Unità fisiche dal CSV; standardizzazione stimata nel fit della CNN",
    "CHANNEL_UNITS": "README del dataset: ampiezza sEMG in mV",
    "SAMPLE_BITS": "Formato float32 del loader; non si assume la risoluzione ADC",
    "TRIADS": "Gli ingressi sEMG sono canali scalari",
    "LABEL_NAMES": "Colonna Status del CSV, control=0 e PD=1",
    "ALL_SUBJECTS": "53 ID verificati nella scansione del CSV (1–54, senza 5)",
    "SPECTRAL_BANDS": "Griglia monolatera 0–500 Hz usata per MNF e MDF",
    "DATASET_SOURCE": "README del dataset sEMG fornito per il corso e DOI 10.17632/brpx8jwsh7.2",
    "A2_BANDPASS_HZ": "Configurazione A2 scelta in validazione; review DOI 10.3390/s26102927, sezione 5.2",
    "A2_BUTTERWORTH_ORDER": "Configurazione A2: prototipo N=4, ordine complessivo 8",
    "A2_WARMUP_SAMPLES": "Configurazione A2: primo secondo scartato per il transitorio iniziale",
    "N_REFERENCE_WINDOWS": "Conteggio dalla pipeline A2, 748 acquisizioni; verificato dal loader sul CSV del corso",
}


# --- energy and channel constants -----------------------------------------
# Block 5.1. e_mac_J = kappa * f^2 * gamma, values of QPART Table II (arXiv:2506.23934).
ENERGY = {
    "e_mac_J": 0.6e-9,        # per MAC on the node
    "e_bit_lowpower_J": 240e-9,   # 60 mW at 250 kbit/s, IEEE 802.15.4
    "e_bit_mobile_J": 70e-9,      # 700 mW at 10 Mbit/s, cellular
    "rate_lowpower_bps": 250e3,
    "rate_mobile_bps": 10e6,
    "usable_fraction": 0.60,      # usable share of the channel
}
