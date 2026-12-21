"""MotionSense → work/windows.npz, the file every later step of the tutorial reads.

The contract of the library (train.load_reference_windows, io.save_windows):
    X        (W, T, C) float32, physical units, channels in the order of config.SENSOR_CHANNELS
    y        (W,) int64, the index of the class in config.LABEL_NAMES
    subject  (W,) str, the person: the unit of the split by person
    purity   (W,) float32, the share of samples of the window that carry y

MotionSense (Malekzadeh et al., IoTDI 2019): 24 people, an iPhone in the front trouser
pocket, 50 Hz, 15 trials, each trial one activity. We read folder A (DeviceMotion):
    A_DeviceMotion_data/<activity>_<trial>/sub_<person>.csv
with the columns gravity.x/y/z and userAcceleration.x/y/z in g, rotationRate.x/y/z in rad/s.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from iomtlab.config import DATA_DIR, LABEL_NAMES, REPO_ROOT, WINDOW_SHIFT, WINDOW_SIZE
from iomtlab.io import save_windows
from iomtlab.signal.windowing import make_windows

G = 9.80665                                        # m/s² per g: the library works in m/s², as the TUG
ACTIVITY = {"dws": "DOWNSTAIRS", "ups": "UPSTAIRS", "wlk": "WALKING",
            "jog": "JOGGING", "sit": "SITTING", "std": "STANDING"}   # folder prefix → class name


def read_trial(path):
    """One CSV of folder A → (N, 6) array: total acceleration in m/s², then angular rate in rad/s."""
    df = pd.read_csv(path, index_col=0)
    acc = df[[f"gravity.{a}" for a in "xyz"]].to_numpy() + df[[f"userAcceleration.{a}" for a in "xyz"]].to_numpy()
    gyro = df[[f"rotationRate.{a}" for a in "xyz"]].to_numpy()
    # gravity + userAcceleration = what an accelerometer measures (in g); × G to have m/s²
    return np.hstack([acc * G, gyro]).astype(np.float32)


def load(data_dir=DATA_DIR, size=WINDOW_SIZE, shift=WINDOW_SHIFT):
    """Every trial of every person, cut into windows of size samples with step shift.

    Windows never cross two trials: each file is cut on its own. Returns the dict of io.save_windows.
    """
    parts = {"X": [], "y": [], "subject": [], "purity": [], "trial": []}
    for folder in sorted(Path(data_dir).glob("*_*")):            # dws_1, dws_11, ..., wlk_8
        prefix, trial = folder.name.split("_")
        label = LABEL_NAMES.index(ACTIVITY[prefix])
        for f in sorted(folder.glob("sub_*.csv")):
            person = f"s{int(f.stem.split('_')[1]):02d}"         # sub_7.csv → "s07"
            signals = read_trial(f)
            labels = np.full(len(signals), label)                # one activity per trial
            Xw, yw, pw = make_windows(signals, labels, size, shift)
            parts["X"].append(Xw); parts["y"].append(yw); parts["purity"].append(pw)
            parts["subject"].append(np.full(len(yw), person)); parts["trial"].append(np.full(len(yw), folder.name))
    return {k: np.concatenate(v) for k, v in parts.items()}


if __name__ == "__main__":
    W = load()
    p = save_windows(REPO_ROOT / "work" / "windows.npz", W)
    print(f"{p}: X {W['X'].shape}, {len(np.unique(W['subject']))} people, "
          f"windows per class {np.bincount(W['y'], minlength=len(LABEL_NAMES))}")
