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
#: TUG data, one sNN folder per subject; $IOMTLAB_DATA_DIR overrides it.
DATA_DIR = Path(os.environ.get("IOMTLAB_DATA_DIR", REPO_ROOT / "data" / "DATA"))
#: Results of the deployed TUG system and the video reference (30 subjects), linked by
#: scripts/get_data.py --from; $IOMTLAB_TUG_DIR overrides it.
TUG_RESULTS_DIR = Path(os.environ.get("IOMTLAB_TUG_DIR",
                                      REPO_ROOT / "data" / "tug-results"))

# --- signal pipeline --------------------------------------------------------
TARGET_HZ = 50.0
WINDOW_SIZE = 50   # 1 s
WINDOW_SHIFT = 25  # 50 % overlap

SENSOR_CHANNELS = ["x_acc", "y_acc", "z_acc", "x_gyro", "y_gyro", "z_gyro"]
N_CHANNELS = len(SENSOR_CHANNELS)

# Full scale per device [m/s², rad/s], from the sensor datasheets. Used for the int16 samples of Lab 1 and as
# the clipping limit of the network input (experiments_nn): it must be above the largest |value| of the data.
FULL_SCALE = {
    "sp": {"acc": 78.45317840576172, "gyro": 17.45274543762207},
    "sw": {"acc": 78.4532, "gyro": 34.906586},
}

# --- labels -----------------------------------------------------------------
LABEL_NAMES = ["SEATED", "STANDING_UP", "WALKING", "TURNING", "SITTING_DOWN"]
LABEL_MAP = {name: i for i, name in enumerate(LABEL_NAMES)}
N_CLASSES = len(LABEL_NAMES)

# Short, under-represented classes: most mixed windows contain one of them.
TRANSIENT_LABELS = ["STANDING_UP", "SITTING_DOWN", "TURNING"]

# --- subjects ---------------------------------------------------------------
ALL_SUBJECTS = [f"s{i:02d}" for i in range(1, 24)]

# Phone orientation in the pocket (executions_info.csv).
SUBJECT_ORIENTATIONS = {
    "s01": "back_inv", "s02": "front_inv", "s03": "back_inv", "s04": "back_inv",
    "s05": "front",    "s06": "back",      "s07": "front",    "s08": "back_inv",
    "s09": "back_inv", "s10": "back",      "s11": "back_inv", "s12": "front_inv",
    "s13": "back_inv", "s14": "back_inv",  "s15": "back_inv", "s16": "front",
    "s17": "front_inv","s18": "front",     "s19": "back",     "s20": "back",
    "s21": "front",    "s22": "back_inv",  "s23": "back_inv",
}


# --- dataset description ----------------------------------------------------
# spec._tug() builds the active DatasetSpec from the constants above and below.
# A fork on another dataset changes them here only.
DATASET_NAME = "tug"
DATASET_SOURCE = "Matey-Sanz, Casteleyn e Granell, Data in Brief 51, 2023; Zenodo 8398688"
DEVICE = "sp"                                   # default key of FULL_SCALE
# key of FULL_SCALE[DEVICE] for each channel
CHANNEL_SCALE = ["acc", "acc", "acc", "gyro", "gyro", "gyro"]
CHANNEL_UNITS = ["m/s²", "m/s²", "m/s²", "rad/s", "rad/s", "rad/s"]
CHANNEL_SHORT = ["ax", "ay", "az", "gx", "gy", "gz"]   # feature names: mean_ax, ...
SAMPLE_BITS = 16                                # bits of a raw sample on the node
# three-axis sensors, as channel indices: norm features, rotate augmentation; [] if none
TRIADS = [(0, 1, 2), (3, 4, 5)]
TRIAD_NAMES = ["a", "w"]                        # mean_anorm, mean_wnorm, ...
CLASS_SHORT = ["seduto", "si alza", "cammina", "gira", "si siede"]   # figures
# Hz, below TARGET_HZ / 2 (features.spectral)
SPECTRAL_BANDS = [(0.0, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 25.0)]

# --- where every value of the dataset comes from ------------------------------
# One entry per constant: its source, or "assumption: ..." and where it is checked (check_fork).
CONFIG_SOURCES = {
    "TARGET_HZ": "course choice: common rate of phone and watch after resampling (Lab 2)",
    "WINDOW_SIZE": "course choice: 1 s windows (Lab 2)",
    "WINDOW_SHIFT": "course choice: 50 % overlap (Lab 2)",
    "SENSOR_CHANNELS": "accelerometer and gyroscope of the dataset (Matey-Sanz et al., Data in Brief 51, 2023)",
    "FULL_SCALE": "full scale declared by the sensors of the two devices (Lab 1)",
    "CHANNEL_SCALE": "which full scale each channel uses: acc for x/y/z_acc, gyro for x/y/z_gyro",
    "CHANNEL_UNITS": "units of the dataset files: m/s² and rad/s",
    "SAMPLE_BITS": "assumption: 16-bit samples on the node (Lab 5, four tests)",
    "TRIADS": "the two three-axis sensors: accelerometer and gyroscope",
    "LABEL_NAMES": "the five phases of the TUG test annotated in the dataset",
    "ALL_SUBJECTS": "the people of the dataset",
    "SPECTRAL_BANDS": "course choice: bands below 25 Hz = TARGET_HZ / 2 (Lab 2)",
    "DATASET_SOURCE": "the paper of the dataset",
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
