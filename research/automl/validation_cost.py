"""Measure validation costs on fold 0 training partitions without making outer predictions."""

import argparse
import csv
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter

from benchmarks import timed, validation, validation_midpoint
from benchmarks.run import SETTINGS, THREAD_ENV

MODES = ("holdout", "cv3", "cv8")
TRIALS = 18
OUTPUT = Path(__file__).with_name("validation_cost.csv")


def measure(job):
    from flaml import tune
    from threadpoolctl import threadpool_limits

    from benchmarks import data
    from flaml_ensemble import CaruanaAutoML

    task, seed, order = job
    X, y, splits, fingerprint = timed._load(task, data.DEFAULT_CACHE)
    train = splits[0][0]
    name, metric = data.TASKS[task]
    options = dict(SETTINGS, seed=seed, max_iter=TRIALS, metric=metric)
    options["task"] = "regression" if metric == "rmse" else "classification"
    rows = []
    with threadpool_limits(1):
        for mode in order:
            options["eval_method"] = "holdout" if mode == "holdout" else "cv"
            options["n_splits"] = 8 if mode == "cv8" else 3
            options["estimator_list"] = SETTINGS["estimator_list"].copy()
            options["custom_hp"] = {
                family: {
                    "n_estimators": {
                        "domain": tune.lograndint(4, timed.MAX_TREES + 1),
                        "init_value": 4,
                        "low_cost_init_value": 4,
                    }
                }
                for family in options["estimator_list"]
            }
            features = X.iloc[train].reset_index(drop=True)
            labels = y[train]
            model = CaruanaAutoML()
            start = perf_counter()
            model.fit(features, labels, **options)
            elapsed = perf_counter() - start
            if model.automl_.modelcount != TRIALS:
                raise RuntimeError(f"Trial count mismatch on {task}, {seed}, {mode}")
            rows.append(
                {
                    "task_id": task,
                    "dataset": name,
                    "metric": metric,
                    "fold": 0,
                    "seed": seed,
                    "mode": mode,
                    "trials": TRIALS,
                    "seconds": elapsed,
                    "selection_seconds": model.selection_seconds_,
                    "extra_refit_seconds": model.refit_seconds_,
                    "members": len(model.members_),
                    "fingerprint": fingerprint,
                }
            )
    print(name, seed, [(r["mode"], round(r["seconds"], 2)) for r in rows], flush=True)
    return rows


def summary(rows):
    task_ids = set(timed.BUDGETS) | set(validation.TASKS)
    if len(rows) != len(task_ids) * len(timed.SEEDS) * len(MODES):
        raise ValueError("Unexpected number of timing records")
    for row in rows:
        elapsed = float(row["seconds"])
        if (
            int(row["trials"]) != TRIALS
            or int(row["fold"]) != 0
            or not math.isfinite(elapsed)
            or elapsed <= 0
        ):
            raise ValueError(f"Invalid timing record for task {row['task_id']}")
    for label, budget in [
        ("original", timed.BUDGETS),
        ("1x", validation.budgets(1)),
        ("1.5x", validation_midpoint.budgets()),
        ("2x", validation.budgets(2)),
        ("4x", validation.budgets(4)),
    ]:
        times = {}
        for task in budget:
            for mode in MODES:
                block = [r for r in rows if int(r["task_id"]) == task and r["mode"] == mode]
                if sorted(int(r["seed"]) for r in block) != sorted(timed.SEEDS):
                    raise ValueError(f"Incomplete timing block for {task} and {mode}")
                times[task, mode] = median(float(r["seconds"]) for r in block)
        for mode in MODES:
            ratio = median(times[t, mode] / times[t, "holdout"] for t in budget)
            within = sum(times[t, mode] <= budget[t]["seconds_per_fit"] for t in budget)
            print(f"{label} {mode} median ratio {ratio:.2f}, within nominal seconds {within}/{len(budget)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--summarize", action="store_true", help="Read saved measurements without training")
    args = parser.parse_args()
    if args.summarize:
        with args.output.open(encoding="utf-8", newline="") as handle:
            summary(list(csv.DictReader(handle)))
        return

    for key in THREAD_ENV:
        os.environ[key] = "1"
    budgets = timed.BUDGETS | validation.budgets(2)
    jobs = []
    for i, task in enumerate(sorted(budgets, key=lambda t: -budgets[t]["seconds_per_fit"])):
        for j, seed in enumerate(timed.SEEDS):
            offset = (i + j) % len(MODES)
            jobs.append((task, seed, MODES[offset:] + MODES[:offset]))
    with ProcessPoolExecutor(
        max_workers=4,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=validation._initialize_worker,
    ) as pool:
        rows = [r for block in pool.map(measure, jobs) for r in block]
    summary(rows)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
