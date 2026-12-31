"""Compare the two selectors on identical, already trained FLAML trial libraries."""

import argparse
import csv
import gzip
import json
import multiprocessing as mp
import os
import pickle
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from flaml_ensemble._capture import Fold, ValidationMetric
from flaml_ensemble._fast import select_fast
from flaml_ensemble.selection import select_ensemble

from ..portfolio_run import _score_predictions
from ..run import THREAD_ENV, _digest
from ..specialists.collect import OUT as PREVIOUS
from ..specialists.collect import cache_file

OUT = Path("results/improvements")


def paired(case, archived, repeats):
    lib = case["holdout"]
    n = 15
    order = np.argsort(lib["losses"][:n], kind="stable")
    pred = lib["validation"][order]
    losses = np.asarray(lib["losses"])[order]
    classes = None if pred.ndim == 2 else np.arange(pred.shape[-1])
    metric = ValidationMetric(case["metric"], classes, 1)
    metric.folds = [Fold(lib["y"], None, None)]
    if not (
        case["split"] == archived["split"]
        and case["input_digest"] == archived["input_digest"]
        and _digest(lib["trace"][:n]) == archived["digest"]
    ):
        raise ValueError(f"Different library for {case['key']}")

    def reference():
        return select_ensemble(
            pred,
            metric.score,
            maximize=metric.maximize,
            iterations=n,
            max_candidates=50,
            classification=classes is not None,
        )

    def accelerated():
        return select_fast(pred, metric, iterations=n, max_candidates=50, losses=losses)

    results, times = {}, {"reference": [], "accelerated": []}
    funcs = {"reference": reference, "accelerated": accelerated}
    for i in range(repeats):
        for name in list(funcs) if (case["seed"] + case["fold"] + i) % 2 else list(reversed(funcs)):
            start = perf_counter()
            result = funcs[name]()
            times[name].append(perf_counter() - start)
            if name in results and results[name] != result:
                raise ValueError("Non-deterministic selection")
            results[name] = result
    ref, fast = results["reference"], results["accelerated"]
    w = np.asarray(fast.weights)
    w = w / w.max()
    w /= w.sum()
    prediction = sum(
        weight * lib["test_pred"][lib["ids"][order[i]]] for i, weight in zip(fast.indices, w, strict=True)
    )
    if classes is not None:
        prediction /= prediction.sum(axis=1, keepdims=True)
    score = _score_predictions(prediction, case["test_y"], case["metric"], classes)
    return {
        **{k: case[k] for k in ("key", "size", "fold", "seed", "metric")},
        "trajectory_equal": ref.trajectory == fast.trajectory,
        "weights_equal": ref.indices == fast.indices
        and ref.weights == fast.weights
        and ref.best_size == fast.best_size,
        "validation_difference": abs(fast.score - ref.score),
        "test_difference": abs(score - archived["score"]),
        "reference_seconds": median(times["reference"]),
        "accelerated_seconds": median(times["accelerated"]),
        "repeats": repeats,
    }


def job(item):
    row, repeats = item
    key = tuple(row[k] for k in ("key", "size", "fold", "seed"))
    path = cache_file(key)
    with path.open("rb") as src:
        case = pickle.load(src)  # Only locally trained libraries are supported.
    if tuple(case[k] for k in ("key", "size", "fold", "seed")) != key:
        raise ValueError(f"Unexpected checkpoint at {path}")
    return paired(case, row, repeats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1 or args.workers < 1 or any(os.getenv(k) != "1" for k in THREAD_ENV):
        parser.error("Use positive counts and single-thread numerical libraries.")
    records = []
    for phase in ("dev", "large"):
        with gzip.open(PREVIOUS / f"{phase}-base.jsonl.gz") as src:
            records.extend(r for r in map(json.loads, src) if r["arm"] == "B" and r["regime"] == "trials")
    if len(records) != 1242:
        raise ValueError("Expected 69 datasets, three starts and six cases per start")
    OUT.mkdir(parents=True, exist_ok=True)
    with mp.get_context("fork").Pool(args.workers) as pool:
        rows = []
        for i, row in enumerate(pool.imap_unordered(job, [(r, args.repeats) for r in records]), 1):
            rows.append(row)
            if i % 100 == 0 or i == len(records):
                print(i, "cases", sum(not r["trajectory_equal"] for r in rows), "different paths", flush=True)
    rows.sort(key=lambda r: tuple(r[k] for k in ("key", "size", "fold", "seed")))
    with (OUT / "parity.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for name in ("roc_auc", "log_loss", "rmse", "all"):
        subset = [r for r in rows if name in ("all", r["metric"])]
        before = sum(r["reference_seconds"] for r in subset)
        after = sum(r["accelerated_seconds"] for r in subset)
        print(
            name,
            len(subset),
            "reference",
            round(before, 3),
            "accelerated",
            round(after, 3),
            "ratio",
            round(before / after, 2),
        )
    if any(
        not (
            r["weights_equal"]
            and r["trajectory_equal"]
            and r["validation_difference"] <= 1e-12
            and r["test_difference"] <= 1e-12
        )
        for r in rows
    ):
        raise ValueError("Non-equivalent results. Inspect parity.csv.")


if __name__ == "__main__":
    main()
