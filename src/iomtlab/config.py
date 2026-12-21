"""Constants of the tutorial fork (MotionSense): paths, sampling, labels, subjects, energy."""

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
#: MotionSense folder A; $IOMTLAB_DATA_DIR overrides it.
DATA_DIR = Path(os.environ.get("IOMTLAB_DATA_DIR", REPO_ROOT / "data" / "motionsense" / "A_DeviceMotion_data"))
#: Results of the deployed TUG system and the video reference (30 subjects), linked by
#: scripts/get_data.py --from; $IOMTLAB_TUG_DIR overrides it.
TUG_RESULTS_DIR = Path(os.environ.get("IOMTLAB_TUG_DIR",
                                      REPO_ROOT / "data" / "tug-results"))

# --- signal pipeline --------------------------------------------------------
TARGET_HZ = 50.0
WINDOW_SIZE = 100  # 2 s
WINDOW_SHIFT = 50  # 50 % overlap

SENSOR_CHANNELS = ["x_acc", "y_acc", "z_acc", "x_gyro", "y_gyro", "z_gyro"]
N_CHANNELS = len(SENSOR_CHANNELS)

# Full scale per device [m/s², rad/s], from the sensor datasheets. Used for the int16 samples of Lab 1 and as
# the clipping limit of the network input (experiments_nn): it must be above the largest |value| of the data.
FULL_SCALE = {
    "iphone": {"acc": 8 * 9.80665, "gyro": 2000 * 3.141592653589793 / 180},   # assumption: ±8 g, ±2000 °/s
}

# --- labels -----------------------------------------------------------------
LABEL_NAMES = ["DOWNSTAIRS", "UPSTAIRS", "WALKING", "JOGGING", "SITTING", "STANDING"]
LABEL_MAP = {name: i for i, name in enumerate(LABEL_NAMES)}
N_CLASSES = len(LABEL_NAMES)

# Short, under-represented classes: most mixed windows contain one of them.
TRANSIENT_LABELS = []   # one activity per trial

# --- subjects ---------------------------------------------------------------
ALL_SUBJECTS = [f"s{i:02d}" for i in range(1, 25)]

# Phone orientation in the pocket (executions_info.csv).
SUBJECT_ORIENTATIONS = {}   # not reported by MotionSense


# --- dataset description ----------------------------------------------------
# spec._tug() builds the active DatasetSpec from the constants above and below.
# A fork on another dataset changes them here only.
DATASET_NAME = "motionsense"
DATASET_SOURCE = "Malekzadeh et al., IoTDI 2019; github.com/mmalekzadeh/motion-sense, licenza MIT"
DEVICE = "iphone"                                   # default key of FULL_SCALE
# key of FULL_SCALE[DEVICE] for each channel
CHANNEL_SCALE = ["acc", "acc", "acc", "gyro", "gyro", "gyro"]
CHANNEL_UNITS = ["m/s²", "m/s²", "m/s²", "rad/s", "rad/s", "rad/s"]
CHANNEL_SHORT = ["ax", "ay", "az", "gx", "gy", "gz"]   # feature names: mean_ax, ...
SAMPLE_BITS = 16                                # bits of a raw sample on the node
# three-axis sensors, as channel indices: norm features, rotate augmentation; [] if none
TRIADS = [(0, 1, 2), (3, 4, 5)]
TRIAD_NAMES = ["a", "w"]                        # mean_anorm, mean_wnorm, ...
CLASS_SHORT = ["scende", "sale", "cammina", "corre", "seduto", "in piedi"]   # figures
# Hz, below TARGET_HZ / 2 (features.spectral)
SPECTRAL_BANDS = [(0.0, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 25.0)]

# --- where every value of the dataset comes from ------------------------------
# One entry per constant: its source, or "assumption: ..." and where it is checked (check_fork).
CONFIG_SOURCES = {
    "TARGET_HZ": "README of the dataset: 50 Hz; the CSV files have no time column, so not checkable",
    "WINDOW_SIZE": "2 s: two steps or more (one gait cycle) in the stairs and walking windows; tutorial Part 3",
    "WINDOW_SHIFT": "50 % overlap, as in the course",
    "SENSOR_CHANNELS": "folder A (DeviceMotion): gravity + userAcceleration, rotationRate (README)",
    "FULL_SCALE": "assumption: ±8 g, ±2000 °/s (no public datasheet); largest |value| in the data 79.6 m/s² (ax, 4 windows)",
    "CHANNEL_SCALE": "acc for the three accelerations, gyro for the three rotation rates",
    "CHANNEL_UNITS": "g × 9.80665 = m/s² (loader); rotationRate in rad/s (Core Motion)",
    "SAMPLE_BITS": "assumption: 16-bit samples on the node, as in the course",
    "TRIADS": "accelerometer and gyroscope, three axes each",
    "LABEL_NAMES": "the six activities of the 15 trials (README)",
    "ALL_SUBJECTS": "24 people (data_subjects_info.csv)",
    "SPECTRAL_BANDS": "the bands of the course, all below 25 Hz = TARGET_HZ / 2",
    "DATASET_SOURCE": "Malekzadeh et al., IoTDI 2019",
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
