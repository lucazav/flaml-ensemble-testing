"""Compare the branch's two selection paths on archived 15-trial search holdouts."""

import json
import multiprocessing as mp
import pickle
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from flaml.automl.ensemble import CaruanaSelection, _select
from threadpoolctl import threadpool_limits

MANIFEST = Path("results/prospective/frozen.json")
CACHE = Path(".cache/prospective/library")


def check(case):
    key, fold, seed = case
    with (CACHE / f"{key}-{fold}-{seed}.pkl").open("rb") as f:
        row = pickle.load(f)  # Only load locally generated trial libraries.
    lib = row["library"]
    libpred = list(lib["validation"][:15])
    original_order = sorted(range(15), key=lambda i: lib["losses"][i])
    predictions = [libpred[i] for i in original_order]
    model = object.__new__(CaruanaSelection)
    model.metric = row["metric"]
    model.classes = np.arange(predictions[0].shape[1]) if predictions[0].ndim == 2 else None
    model.n_folds = 1
    model.folds = [(lib["y"], None)]
    start = perf_counter()
    expected = _select(predictions, model._score, 15)
    reference = perf_counter() - start
    start = perf_counter()
    actual = _select(
        predictions, model._score, 15, metric=model.metric, folds=model.folds, classes=model.classes
    )
    elapsed = perf_counter() - start
    if actual != expected or list(actual[0]) != list(expected[0]):
        raise ValueError(f"Accelerated and reference selection differ for {case}")
    return (model.metric, reference, elapsed)


def main():
    manifest = json.loads(MANIFEST.read_text())
    with threadpool_limits(1), mp.Pool(4) as pool:
        results = pool.map(
            check, [(key, *case) for key in manifest["manifest"] for case in manifest["cases"]]
        )
    print("Matching members, order, weights and validation score:", Counter(metric for metric, *_ in results))
    for metric in sorted({r[0] for r in results}):
        t = [r[1:] for r in results if r[0] == metric]
        print(metric, "reference, accelerated selection seconds:", *(round(x, 3) for x in np.sum(t, axis=0)))


if __name__ == "__main__":
    main()
