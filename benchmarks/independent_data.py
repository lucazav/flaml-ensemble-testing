"""Identify the independent panel and verify row-level partitions."""

import hashlib
import importlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

from flaml_portfolio._search import METRICS

from .advisor import profile_training
from .run import _digest

CACHE = Path(".cache/independent")
OUTPUT = Path("results/independent")
SOURCES = Path(__file__).with_name("portfolio") / "sources.json"


def _hash_array(values):
    return hashlib.sha256(np.asarray(values, dtype="<u8").tobytes()).hexdigest()


def prepare(key, kind, meta, X, y, splits):
    """Validate all input assumptions before fitting even a training pilot."""
    for field in ("name", "target", "url", "data_url", "origin", "data_sha256"):
        if not meta.get(field):
            raise ValueError(f"{key} lacks {field}")
    if not re.fullmatch("[a-f0-9]{64}", meta["data_sha256"]):
        raise ValueError(f"Invalid digest for {key}")
    X, y = X.reset_index(drop=True), np.asarray(y)
    if kind == "regression":
        y = y.astype(float)
    if X.columns.has_duplicates or not X.shape[1]:
        raise ValueError(f"Invalid predictors for {key}")
    X.columns = X.columns.map(str)
    profile = profile_training(X, y, task=kind)
    if profile["target_copies"] or X.columns.has_duplicates:
        raise ValueError(f"Duplicate names or target copies for {key}")
    if np.isinf(X.select_dtypes(include="number").to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError(f"Infinite features in {key}")
    source = "official"
    if splits is None:
        source = "shuffled-701"
        splitter = KFold if kind == "regression" else StratifiedKFold
        splits = dict(enumerate(splitter(10, shuffle=True, random_state=701).split(X, y)))
    if set(splits) != set(range(10)):
        raise ValueError(f"Missing folds in {key}")
    rows = np.arange(len(y))
    coverage = np.zeros(len(y), dtype=int)
    lookup = pd.util.hash_pandas_object(X, index=False).to_numpy()
    overlap = 0
    folds = []
    for fold in range(10):
        train, test = map(np.asarray, splits[fold])
        if (
            min(len(train), len(test)) < 1
            or any(a.dtype.kind not in "iu" for a in (train, test))
            or not np.array_equal(np.sort(np.r_[train, test]), rows)
        ):
            raise ValueError(f"Invalid partition for {key}/{fold}")
        if kind == "regression":
            if np.ptp(y[train]) == 0:
                raise ValueError(f"Constant regression fold in {key}")
        else:
            counts = np.unique(y[train], return_counts=True)[1]
            if (
                len(counts) != profile["classes"]
                or counts.min() < 8
                or len(np.unique(y[test])) != len(counts)
            ):
                raise ValueError(f"Insufficient support in {key} fold {fold}")
        coverage[test] += 1
        overlap += int(np.isin(lookup[test], lookup[train]).sum())
        folds.append(
            {
                "train": len(train),
                "test": len(test),
                "sha256": _digest([_hash_array(train), _hash_array(test)]),
            }
        )
    if not np.all(coverage == 1):
        raise ValueError(f"Test folds do not cover {key} exactly once")
    info = meta | {
        "key": key,
        "kind": kind,
        "metric": METRICS[kind],
        "rows": len(X),
        "features": X.shape[1],
        "categorical": len(X.select_dtypes(exclude="number").columns),
        "classes": profile["classes"],
        "min_class_count": profile["min_class_count"],
        "rows_with_missing": profile["rows_with_missing"],
        "duplicate_rows": profile["duplicate_rows"],
        "test_rows_with_train_match": overlap,
        "split_source": source,
        "folds": folds,
        "predictors_sha256": _hash_array(np.sort(lookup)),
        "input_sha256": _digest(
            [
                list(X.columns),
                list(map(str, X.dtypes)),
                _hash_array(lookup),
                _hash_array(pd.util.hash_array(y)),
            ]
        ),
    }
    info["source_features"] = list(X.columns)
    X.columns = [f"x{i}" for i in range(X.shape[1])]
    return info, X, y, splits


def unique(tasks):
    """Guard against reserved identifiers, aliases, byte and row duplicates."""
    prior = json.loads(SOURCES.read_text())
    seen = {
        field: set()
        for field in ("origin", "name", "dataset_id", "task_id", "data_sha256", "predictors_sha256", "key")
    }
    for i, row in enumerate(prior["reserved"] + prior["tasks"] + tasks):
        for field, pool in seen.items():
            value = row.get(field)
            if value is None:
                continue
            if field in ("name", "origin"):
                value = re.sub(r"[^a-z0-9]", "", str(value).lower())
            else:
                value = str(value)
            if i >= len(prior["reserved"]) + len(prior["tasks"]) and value in pool:
                raise ValueError(f"Reserved or duplicate {field}: {row['name']} {value}")
            pool.add(value)


def panel(cache=CACHE):
    datasets = {}
    for kind in METRICS:
        module = importlib.import_module(f"benchmarks.independent_{kind}")
        source = cache / kind
        source.mkdir(parents=True, exist_ok=True)
        for i, item in enumerate(module.build(source), 1):
            key = f"{kind[0]}{i:02d}"
            datasets[key] = prepare(key, kind, *item)
    manifest = [item[0] for item in datasets.values()]
    unique(manifest)
    if Counter(row["kind"] for row in manifest) != dict.fromkeys(METRICS, 20):
        raise ValueError("Expected 20 independent datasets of each kind")
    return datasets
