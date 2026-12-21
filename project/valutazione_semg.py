"""Riproduce RF48/C3 sulla partizione 42/11 e nelle due LOSO del progetto."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from iomtlab import config
from dati_semg import (FEATURES, METADATA, WINDOWS, WORK, historical_order,
                       prepare_inputs, read_features, read_metadata)
from models import c3_scores, configure_c3, rf48_scores
from partizioni import TEST, VALIDATION


TARGET_ID = "29"
THRESHOLD = 0.5
RESULTS = WORK / "riproduzione_semg"
MODELS = ("RF48", "C3")
LOSO_SCENARIOS = ("LOSO53", "LOSO53_sui_52", "LOSO52")


def metrics(meta, scores):
    """Macro-F1 aggregato fuori fit; media degli score e soglia a livello persona."""
    truth = meta.Status.eq("PD").to_numpy()
    predicted = scores >= THRESHOLD
    people = meta.assign(score_PD=scores).groupby("ID").agg(Status=("Status", "first"), score=("score_PD", "mean"))
    person_truth = people.Status.eq("PD").to_numpy()
    person_pred = people.score.to_numpy() >= THRESHOLD
    return dict(macro_f1=float(f1_score(truth, predicted, labels=[0, 1], average="macro", zero_division=0)),
                accuracy=float(accuracy_score(truth, predicted)),
                matrice=confusion_matrix(truth, predicted, labels=[0, 1]).tolist(),
                f1_soggetti=float(f1_score(person_truth, person_pred, labels=[0, 1], average="macro", zero_division=0)),
                matrice_soggetti=confusion_matrix(person_truth, person_pred, labels=[0, 1]).tolist(),
                soggetti_corretti=int((person_truth == person_pred).sum()), n_soggetti=len(people), n_finestre=len(meta))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(model):
    modules = (Path(__file__), Path(__file__).with_name("models.py"),
               Path(__file__).with_name("partizioni.py"), Path(config.__file__))
    source = FEATURES if model == "RF48" else WINDOWS
    versions = f"{np.__version__}|{pd.__version__}|{sklearn.__version__}|{torch.__version__}"
    tagged = "".join(digest(path) for path in (source, METADATA, *modules)) + versions
    return hashlib.sha256(tagged.encode()).hexdigest()


def cnn_cache(meta, order):
    """Channels-first, historical order, mmap shared by all C3 folds."""
    source = f"{digest(WINDOWS)}|{digest(METADATA)}|{','.join(TEST)}"
    key = hashlib.sha256(source.encode()).hexdigest()
    path = WORK / f"c3_finestre_{key[:12]}.npy"
    if not path.exists():
        with TemporaryDirectory(prefix="c3-", dir=WORK) as tmp:
            draft = Path(tmp) / path.name
            cache = np.lib.format.open_memmap(draft, mode="w+", dtype=np.float32,
                                              shape=(len(meta), config.N_CHANNELS, config.WINDOW_SIZE))
            with np.load(WINDOWS, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["subject"], meta.ID.to_numpy(dtype=str))
                np.testing.assert_array_equal(data["y"], meta.Status.map(config.LABEL_MAP).to_numpy())
                x = data["X"]
                for start in range(0, len(meta), 128):
                    end = start + 128
                    cache[start:end] = x[order[start:end]].transpose(0, 2, 1)
            cache.flush()
            del cache
            draft.replace(path)
    return np.load(path, mmap_mode="r", allow_pickle=False)


def fit_or_resume(model, scenario, label, values, y, train, held, signature):
    folder = RESULTS / model / scenario
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / f"{label}.npz"
    if destination.exists():
        with np.load(destination, allow_pickle=False) as data:
            if data["signature"].item() == signature:
                np.testing.assert_array_equal(data["held"], held)
                return data["scores"]
    started = perf_counter()
    fitter = rf48_scores if model == "RF48" else c3_scores
    scores = fitter(values, y, train, held)
    if scores.shape != held.shape or not np.isfinite(scores).all() or not np.all((0 <= scores) & (scores <= 1)):
        raise ValueError(f"Score non validi: {model}/{scenario}/{label}")
    with TemporaryDirectory(prefix="fit-", dir=folder) as tmp:
        draft = Path(tmp) / destination.name
        np.savez_compressed(draft, held=held, scores=scores, signature=signature)
        draft.replace(destination)
    print(f"{model} · {scenario} · {label}: {perf_counter() - started:.1f} s", flush=True)
    return scores


def run_evaluation(model, protocol, only_id=None):
    if not all(path.exists() for path in (METADATA, FEATURES, WINDOWS)):
        prepare_inputs()
    raw_meta = read_metadata()
    order = historical_order(raw_meta)
    signature = fingerprint(model)
    if model == "RF48":
        values = read_features(raw_meta, order)
    else:
        # The original 42/11 C3 used four CPU threads; the later LOSO used two.
        configure_c3(4 if protocol == "holdout" else 2)
        values = cnn_cache(raw_meta, order)
    meta = raw_meta.iloc[order].reset_index(drop=True)
    y = meta.Status.map(config.LABEL_MAP).to_numpy(dtype=np.int64)
    subjects = meta.ID.to_numpy(dtype=str)

    if protocol == "holdout":
        test = np.isin(subjects, TEST)
        held = np.flatnonzero(test)
        if model == "RF48":
            # The frozen 42/11 forest concatenated train and validation in this order.
            val = np.isin(subjects, VALIDATION)
            train = np.r_[np.flatnonzero(~test & ~val), np.flatnonzero(val)]
        else:
            train = np.flatnonzero(~test)
        scores = fit_or_resume(model, "holdout", "test11", values, y, train, held, signature)
        results = {"holdout": metrics(meta.iloc[held], scores)}
    else:
        people = sorted(set(subjects), key=int)
        predictions = {scenario: np.full(len(meta), np.nan) for scenario in ("LOSO53", "LOSO52")}
        for person in people if only_id is None else [only_id]:
            held_mask = subjects == person
            held = np.flatnonzero(held_mask)
            for scenario, scores in predictions.items():
                if scenario == "LOSO52" and person == TARGET_ID:
                    continue
                eligible = np.ones(len(meta), dtype=bool) if scenario == "LOSO53" else subjects != TARGET_ID
                train = np.flatnonzero(eligible & ~held_mask)
                expected = 52 if scenario == "LOSO53" else 51
                assert len(set(subjects[train])) == expected and not set(subjects[train]) & set(subjects[held])
                scores[held] = fit_or_resume(model, scenario, f"ID{person}", values, y, train, held, signature)
        if only_id is not None:
            return {"ID": only_id, "fold_scorate": {scenario: int(np.isfinite(values).sum())
                                                      for scenario, values in predictions.items()}}
        other = subjects != TARGET_ID
        assert np.isfinite(predictions["LOSO53"]).all()
        assert np.isfinite(predictions["LOSO52"][other]).all() and np.isnan(predictions["LOSO52"][~other]).all()
        results = {
            "LOSO53": metrics(meta, predictions["LOSO53"]),
            "LOSO53_sui_52": metrics(meta.loc[other], predictions["LOSO53"][other]),
            "LOSO52": metrics(meta.loc[other], predictions["LOSO52"][other]),
        }
    destination = RESULTS / f"{model}_{protocol}.json"
    with TemporaryDirectory(prefix="metriche-", dir=RESULTS) as tmp:
        draft = Path(tmp) / destination.name
        draft.write_text(json.dumps({"signature": signature, "metriche": results}, indent=2) + "\n", encoding="utf-8")
        draft.replace(destination)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modello", choices=MODELS, required=True)
    parser.add_argument("--protocollo", choices=("loso", "holdout"), default="loso")
    parser.add_argument("--id", choices=config.ALL_SUBJECTS, help="Esegue solo le fold LOSO del soggetto indicato.")
    args = parser.parse_args()
    if args.id is not None and args.protocollo != "loso":
        parser.error("--id si usa solo con il protocollo LOSO.")
    results = run_evaluation(args.modello, args.protocollo, args.id)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
