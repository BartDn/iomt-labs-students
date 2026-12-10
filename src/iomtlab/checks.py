"""Checks for a project fork: is the dataset described, are the templates there?

check_fork() is the first cell of project/progetto.ipynb. It does not judge the choices (the report
does): it says which pieces of the project are still missing, so that the notebook is not run on the
constants of the course or of the tutorial.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd

#: The constants of config.py that describe a dataset: each needs an entry in CONFIG_SOURCES.
REQUIRED = ("TARGET_HZ", "WINDOW_SIZE", "WINDOW_SHIFT", "SENSOR_CHANNELS", "FULL_SCALE", "CHANNEL_SCALE",
            "CHANNEL_UNITS", "SAMPLE_BITS", "TRIADS", "LABEL_NAMES", "ALL_SUBJECTS", "SPECTRAL_BANDS",
            "DATASET_SOURCE")
#: Datasets that a project cannot use: the course and the tutorial.
TAKEN = ("tug", "motionsense")
#: Classes of the course that do not count as templates.
COURSE_CLASSES = ("MyCNN", "MyLSTM", "MyCNNLSTM", "ExampleCNN", "DeepConvLSTM", "LSTMNet")


def _templates(path):
    """Classes of project/models.py that subclass nn.Module, with their docstrings."""
    tree = ast.parse(Path(path).read_text())
    out = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and any("Module" in ast.unparse(b) or "Conv" in ast.unparse(b)
                                                   for b in node.bases):
            out.append((node.name, ast.get_docstring(node) or ""))
    return out


def check_fork(root=None, min_templates=2):
    """One row per check (passed or not, and why); returns True only if every check passes."""
    from iomtlab import config
    root = Path(root or config.REPO_ROOT)
    rows = []

    def add(check, ok, detail):
        rows.append({"check": check, "passed": bool(ok), "detail": detail})

    add("dataset of the project", config.DATASET_NAME.lower() not in TAKEN,
        f"DATASET_NAME = {config.DATASET_NAME!r}" + ("" if config.DATASET_NAME.lower() not in TAKEN
                                                     else ": the course or the tutorial, not a project"))
    sources = getattr(config, "CONFIG_SOURCES", {})
    missing = [k for k in REQUIRED if not str(sources.get(k, "")).strip()]
    add("a source for every constant", not missing,
        "all present" if not missing else "no source for: " + ", ".join(missing))
    nyquist = config.TARGET_HZ / 2
    high = [b for b in config.SPECTRAL_BANDS if b[1] > nyquist + 1e-9]
    add("spectral bands below fs / 2", not high,
        f"fs / 2 = {nyquist:g} Hz" + ("" if not high else f"; bands above it: {high}"))
    add("one full scale per channel", len(config.CHANNEL_SCALE) == len(config.SENSOR_CHANNELS)
        and all(k in config.FULL_SCALE[config.DEVICE] for k in config.CHANNEL_SCALE),
        f"{len(config.CHANNEL_SCALE)} entries for {len(config.SENSOR_CHANNELS)} channels")
    models = root / "project" / "models.py"
    if models.exists():
        found = [(n, d) for n, d in _templates(models) if n not in COURSE_CLASSES]
        cited = [n for n, d in found if re.search(r"(19|20)\d\d", d)]
        add(f"at least {min_templates} templates in project/models.py", len(cited) >= min_templates,
            f"classes with a reference (a year) in the docstring: {cited or 'none'}")
    else:
        add(f"at least {min_templates} templates in project/models.py", False, "project/models.py does not exist")
    windows = root / "work" / "windows.npz"
    if windows.exists():
        d = np.load(windows, allow_pickle=True)
        shape = d["X"].shape[1:]
        want = (config.WINDOW_SIZE, len(config.SENSOR_CHANNELS))
        groups = len(np.unique(d["subject"]))
        add("work/windows.npz matches config.py", shape == want,
            f"windows {shape}, config {want}; {len(d['X'])} windows, {groups} groups, "
            f"classes {np.bincount(d['y'], minlength=len(config.LABEL_NAMES)).tolist()}")
    else:
        add("work/windows.npz matches config.py", False, "work/windows.npz does not exist: run the loader")
    table = pd.DataFrame(rows).set_index("check")
    try:
        from IPython.display import display
        display(table)
    except ImportError:
        print(table.to_string())
    return bool(table["passed"].all())
