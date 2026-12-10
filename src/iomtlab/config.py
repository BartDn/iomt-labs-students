"""Constants of the course pipeline: paths, sampling, labels, subjects, energy.

The pipeline values (50 Hz, windows of 50 samples with step 25, full-scale
normalisation) are frozen: every lab and every number of the labs
assumes them.
"""

from __future__ import annotations

import os
from pathlib import Path


# --- paths -------------------------------------------------------------------
def _find_root() -> Path:
    """Project root: $IOMTLAB_ROOT, else the first folder holding pyproject.toml
    and src/iomtlab, going up from the working directory or from the package.

    parents[2] of this file would work only for an editable install: with
    pip install . the package sits in site-packages, away from the data.
    Falls back to the working directory.
    """
    env = os.environ.get("IOMTLAB_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    # risalgo le cartelle, prima da quella corrente e poi da quella del pacchetto
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for d in (start, *start.parents):
            if (d / "pyproject.toml").is_file() and (d / "src" / "iomtlab").is_dir():
                return d
    return Path.cwd()


REPO_ROOT = _find_root()
#: Folder with the sNN subfolders. $IOMTLAB_DATA_DIR overrides it, for
#: example with the synthetic data of scripts/make_fake_data.py.
DATA_DIR = Path(os.environ.get("IOMTLAB_DATA_DIR", REPO_ROOT / "data" / "motionsense" / "A_DeviceMotion_data"))
#: Results of the deployed TUG system and the manual video reference, 30
#: subjects. They are not in the Zenodo record: they are in data/chapter4/ of
#: the thesis repository, and scripts/get_data.py --from links them here.
TUG_RESULTS_DIR = Path(os.environ.get("IOMTLAB_TUG_DIR",
                                      REPO_ROOT / "data" / "tug-results"))

# --- signal pipeline --------------------------------------------------------
TARGET_HZ = 50.0
WINDOW_SIZE = 100  # campioni, cioè 2.0 s a 50 Hz
WINDOW_SHIFT = 50  # metà finestra: sovrapposizione del 50%

SENSOR_CHANNELS = ["x_acc", "y_acc", "z_acc", "x_gyro", "y_gyro", "z_gyro"]
N_CHANNELS = len(SENSOR_CHANNELS)

# Fondo scala dichiarato dei sensori [m/s², rad/s]: lo uso per normalizzare e per
# quantizzare in int16. Non uso statistiche dei dati, perché il fondo scala è noto
# sul dispositivo e la stessa normalizzazione vale anche quando il modello gira lì.
FULL_SCALE = {
    # iPhone 6s: datasheet non pubblicato; ipotesi ±8 g e ±2000 °/s (verifica: project/tutorial.ipynb, Part 3)
    "iphone": {"acc": 8 * 9.80665, "gyro": 2000 * 3.141592653589793 / 180},
}

# --- labels -----------------------------------------------------------------
LABEL_NAMES = ["DOWNSTAIRS", "UPSTAIRS", "WALKING", "JOGGING", "SITTING", "STANDING"]
LABEL_MAP = {name: i for i, name in enumerate(LABEL_NAMES)}
N_CLASSES = len(LABEL_NAMES)

# Classi transitorie: brevi e sottorappresentate, sono loro a produrre le finestre
# ambigue quando etichetto per maggioranza.
TRANSIENT_LABELS = []   # ogni prova di MotionSense è una sola attività

# --- subjects ---------------------------------------------------------------
ALL_SUBJECTS = [f"s{i:02d}" for i in range(1, 25)]

# Orientamento del telefono in tasca, per soggetto (da executions_info.csv).
SUBJECT_ORIENTATIONS = {}   # nel TUG serviva per l'orientamento del telefono: MotionSense non lo riporta


# --- dataset description ----------------------------------------------------
# spec.TUG, the dataset object the library reads (models, features, to_input,
# costs, figures), is built from the constants of this file: the ones above
# (TARGET_HZ, WINDOW_SIZE, WINDOW_SHIFT, SENSOR_CHANNELS, FULL_SCALE,
# LABEL_NAMES) and the ones below. A project that forks the repository on
# another dataset changes these values here, and nowhere else.
DATASET_NAME = "motionsense"
DATASET_SOURCE = "Malekzadeh et al., IoTDI 2019; github.com/mmalekzadeh/motion-sense, licenza MIT"
DEVICE = "iphone"                                   # chiave di FULL_SCALE usata di default
# per ogni canale di SENSOR_CHANNELS: la chiave del suo fondo scala in FULL_SCALE[DEVICE]
CHANNEL_SCALE = ["acc", "acc", "acc", "gyro", "gyro", "gyro"]
CHANNEL_UNITS = ["m/s²", "m/s²", "m/s²", "rad/s", "rad/s", "rad/s"]
CHANNEL_SHORT = ["ax", "ay", "az", "gx", "gy", "gz"]   # nei nomi delle feature: mean_ax, ...
SAMPLE_BITS = 16                                # bit di un campione grezzo sul nodo
# terne di canali dello stesso sensore vettoriale (indici in SENSOR_CHANNELS):
# servono alle feature di norma e alla rotazione dell'augmentation; [] se non ce ne sono
TRIADS = [(0, 1, 2), (3, 4, 5)]
TRIAD_NAMES = ["a", "w"]                        # mean_anorm, mean_wnorm, ...
CLASS_SHORT = ["scende", "sale", "cammina", "corre", "seduto", "in piedi"]   # un nome breve per classe
# bande delle feature spettrali (features.spectral), in Hz: devono stare sotto TARGET_HZ / 2
SPECTRAL_BANDS = [(0.0, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 25.0)]

# --- where every value of the dataset comes from ------------------------------
# One entry per constant of the dataset: the source (paper, datasheet, README, section) or
# "assumption: ..." with where it is checked. iomtlab.checks.check_fork() requires all of them.
CONFIG_SOURCES = {
    "TARGET_HZ": "README of the dataset: 50 Hz; the CSV files have no time column, so not checkable",
    "WINDOW_SIZE": "2 s: one gait cycle lasts up to 1.46 s (upstairs, 10th percentile; tutorial Part 3)",
    "WINDOW_SHIFT": "50 % overlap, as in the course",
    "SENSOR_CHANNELS": "folder A (DeviceMotion): gravity + userAcceleration, rotationRate (README)",
    "FULL_SCALE": "assumption: ±8 g, ±2000 °/s (no public datasheet); checked in tutorial Part 3: 4 windows reach 8 g",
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
# Sono i valori delle slide del blocco 5.1. Li tengo qui perché li usano più
# laboratori: ricopiati in ogni notebook, prima o poi divergono.
# e_mac_J non è stampata in nessun articolo: la ricavo come kappa * f^2 * gamma
# con i valori della Table II di QPART (arXiv:2506.23934).
ENERGY = {
    "e_mac_J": 0.6e-9,        # energia per moltiplicazione-accumulo sul nodo
    "e_bit_lowpower_J": 240e-9,   # 60 mW su 250 kbit/s, IEEE 802.15.4
    "e_bit_mobile_J": 70e-9,      # 700 mW su 10 Mbit/s, radio mobile
    "rate_lowpower_bps": 250e3,
    "rate_mobile_bps": 10e6,
    "usable_fraction": 0.60,      # quota del canale che si riesce davvero a usare
}
