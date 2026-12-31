"""Post-hoc sensitivity to convergence warnings from native classification stacking.

Use every classification holdout block, with the original dispatched trials.
Change only the final estimator to scaling and logistic regression with 2,000
iterations. Check that the observed passthrough setting is unchanged.
"""

import csv
import gzip
import json
import os
import warnings
from statistics import mean

import flaml
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from ..portfolio_report import _counts, _delta, _wtl
from ..portfolio_run import _score_predictions
from ..run import THREAD_ENV, _digest, _stack_metadata
from ..specialists.collect import AuditSearch, load_panel
from .pilot import LARGE, OUT, SEEDS, SMALL


def check(block, data):
    key, seed, _ = block["job"]
    meta, frame, target, splits = data
    train, test = splits[0]
    encoder = LabelEncoder().fit(target[train])
    y = encoder.transform(target[train])
    x = frame.iloc[train].reset_index(drop=True)
    stack = AuditSearch()
    stack.extra = {
        "eval_method": "holdout",
        "metric": meta["metric"],
        "n_splits": 3,
        "ensemble": {
            "n_jobs": 1,
            "final_estimator": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        },
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        stack.run(x, y, meta, seed, 3, 15)
    fitted = stack.model.final_estimator_
    previous = block["details"]["stack"]
    runs = {r["method"]: r for r in block["runs"]}
    if not (
        _digest([[t[0], t[1]] for t in stack.trace]) == _digest(previous["dispatch"])
        and runs["stack"]["input"] == meta["input_sha256"]
        and runs["stack"]["split"] == meta["folds"][0]["sha256"]
        and _stack_metadata(stack)["passthrough"] == previous["stack"]["passthrough"]
        and _stack_metadata(stack)["learners"] == previous["stack"]["learners"]
        and isinstance(fitted[0], StandardScaler)
        and isinstance(fitted[1], LogisticRegression)
        and fitted[1].max_iter == 2000
    ):
        raise RuntimeError(f"Different trial, stack or data in {key}, seed {seed}")
    pred = stack.predict_proba(frame.iloc[test].reset_index(drop=True))
    score = _score_predictions(pred, encoder.transform(target[test]), meta["metric"], np.unique(y))
    return {
        "key": key,
        "seed": seed,
        "metric": meta["metric"],
        "passthrough": stack.model.passthrough,
        "dispatch_digest": _digest(previous["dispatch"]),
        "original_warnings": previous["convergence_warnings"],
        "new_warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught),
        "iterations": int(fitted[1].n_iter_.max()),
        "scaled": score,
        **{k: runs[k]["score"] for k in ("stack", "reference", "corrective", "bootstrap") if k in runs},
    }


def main():
    if flaml.__version__ != "3.1.0" or any(os.getenv(k) != "1" for k in THREAD_ENV):
        raise RuntimeError("Use the pinned environment and single-thread numerical libraries.")
    with gzip.open(OUT / "pilot.jsonl.gz") as src:
        blocks = [
            b for b in map(json.loads, src) if b["job"][2] == "holdout" and b["runs"][0]["metric"] != "rmse"
        ]
    warnings.simplefilter("ignore", UserWarning)
    panel = {}
    for phase, keys in (("dev", SMALL), ("large", LARGE)):
        data = load_panel(phase)
        panel.update({k: data[k] for k in keys})
    records = [check(b, panel[b["job"][0]]) for b in blocks]
    if len(records) != 12:
        raise ValueError("Incomplete classification panel")
    with (OUT / "stack_check.csv").open("w", newline="") as src:
        writer = csv.DictWriter(src, fieldnames=[*records[0], "corrective"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    margins = {"reference": [], "bootstrap": []}
    for key in dict.fromkeys(r["key"] for r in records):
        group = [r for r in records if r["key"] == key]
        if [r["seed"] for r in group] != list(SEEDS):
            raise ValueError("Missing or repeated seeds")
        scores = {name: mean(r[name] for r in group) for name in ("stack", "scaled", *margins)}
        print(key, scores, "warnings", sum(r["new_warnings"] for r in group))
        for name, signs in margins.items():
            signs.append(_delta(group[0]["metric"], scores[name], scores["scaled"])["practical_sign"])
    for name, signs in margins.items():
        print(name, "vs scaled stack", _wtl(_counts(signs)))


if __name__ == "__main__":
    main()
