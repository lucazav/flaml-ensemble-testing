"""Measure complete FLAML fits against a common per-dataset wall-time account."""

import argparse
import hashlib
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from .run import SETTINGS, THREAD_ENV, _configuration, _digest, _read_json, _stack_metadata, _write_json

SEEDS = (42, 137, 2026)
METHODS = ("single", "stack", "vote")
MIN_TRIALS = 18
MAX_TRIALS = 150
MAX_TREES = 128
CASES = [(fold, SEEDS[(fold + offset) % len(SEEDS)]) for fold in range(10) for offset in range(len(SEEDS))]
BUDGET_FILE = Path(__file__).with_name("time_budgets.json")
BUDGETS = {int(k): v for k, v in json.loads(BUDGET_FILE.read_text()).items()}


def allowance(nominal, history):
    """Correct a timing imbalance over at most three fits. Never use scores."""
    debt = sum(r["seconds"] - nominal for r in history)
    remaining = len(CASES) - len(history)
    return max(0.35 * nominal, min(1.75 * nominal, nominal - debt / min(3, remaining)))


def reserve(method, pilot, recent, n_trials, cost):
    """Estimate time from the end of the search to a ready-to-use model."""
    if method == "vote":
        unit_cost = median(
            [r["selection_seconds"] / r["candidates"] for r in recent] or [pilot["selection"] / 30]
        )
        refit = median(
            [r["post_seconds"] - r["selection_seconds"] for r in recent]
            or [pilot["refit"] + pilot["single"] / 30]
        )
        return refit + unit_cost * min(50, n_trials)
    if method == "single":
        return median([r["post_seconds"] for r in recent] or [pilot["single"] / 30])
    if not recent:
        return max(0.01, pilot["stack"] - pilot["single"])
    # The cost of the winning trial of each family helps predict the cost
    # of fitting the five-fold stack when the winners change between searches.
    previous = median(r["cost_proxy"] for r in recent)
    ratio = max(0.5, min(2, cost / max(1e-6, previous)))
    return median(r["post_seconds"] for r in recent) * (0.5 + 0.5 * ratio)


def _cost(search, method):
    states = search._search_states
    if method == "stack":
        return sum(state.time2eval_best for state in states.values())
    return states[search.best_estimator].time2eval_best if search.best_estimator else 0.0


def _fit(X, y, metric, method, seed, budget, history):
    """Charge all work within fit, leaving FLAML's own trial and finalization logic intact."""
    from flaml import AutoML, tune

    from flaml_ensemble import CaruanaAutoML

    target = allowance(budget["seconds_per_fit"], history)
    recent = history[-5:]
    options = SETTINGS | {
        "estimator_list": SETTINGS["estimator_list"].copy(),
        "task": "regression" if metric == "rmse" else "classification",
        "metric": metric,
        "max_iter": MAX_TRIALS,
        "custom_hp": {
            name: {
                "n_estimators": {
                    "domain": tune.lograndint(4, MAX_TREES + 1),
                    "init_value": 4,
                    "low_cost_init_value": 4,
                }
            }
            for name in SETTINGS["estimator_list"]
        },
        "seed": seed,
    }
    model = CaruanaAutoML() if method == "vote" else AutoML()
    if method != "vote":
        options["ensemble"] = {"n_jobs": 1} if method == "stack" else False
    original_next = AutoML._select_estimator
    original_search = AutoML._search_sequential
    pilot = budget["pilot_seconds"]
    phase = {}

    def next_estimator(search, active):
        completed = search._track_iter
        if completed >= MIN_TRIALS:
            tail = reserve(method, pilot, recent, completed, _cost(search, method))
            elapsed = perf_counter() - start
            # Center the boundary between two whole trials.
            if elapsed + 0.5 * elapsed / completed + tail >= target:
                return None
        return original_next(search, active)

    def sequential(search):
        result = original_search(search)
        phase["end"] = perf_counter()
        phase["cost"] = _cost(search, method)
        return result

    # Each worker runs exactly one fit at a time. Both hooks are restored
    # even if FLAML raises. The adapter inherits both methods from AutoML.
    with (
        patch.object(AutoML, "_select_estimator", next_estimator),
        patch.object(AutoML, "_search_sequential", sequential),
    ):
        start = perf_counter()
        model.fit(X, y, **options)
        finish = perf_counter()
    search = model.automl_ if method == "vote" else model
    trials = int(search.modelcount)
    if not MIN_TRIALS <= trials <= MAX_TRIALS:
        raise RuntimeError(f"Unexpected completed trial count {trials}")
    stats = {
        "target_seconds": target,
        "seconds": finish - start,
        "search_seconds": phase["end"] - start,
        "post_seconds": finish - phase["end"],
        "cost_proxy": float(phase["cost"]),
        "trials": trials,
        "learner": search.best_estimator,
        "config_id": _digest(
            {k: v.item() if hasattr(v, "item") else v for k, v in search.best_config.items()}
        ),
        "validation_single": 1 - search.best_loss if metric == "roc_auc" else search.best_loss,
    }
    if method == "stack":
        stats["stack"] = _stack_metadata(model)
    if method == "vote":
        stats.update(
            candidates=model.n_candidates_,
            selection_seconds=model.selection_seconds_,
            refit_seconds=model.refit_seconds_,
            strategy=model.chosen_strategy_,
            validation_vote=model.vote_score_,
            trajectory=model.trajectory_,
            positions=model.selection_positions_,
            weights={str(m["trial_id"]): m["weight"] for m in model.members_},
            learners={str(m["trial_id"]): m["learner"] for m in model.members_},
        )
    return model, stats


def _evaluate(model, X, y, metric, options=None):
    import numpy as np
    from sklearn.metrics import log_loss, roc_auc_score, root_mean_squared_error

    predict = model.predict if metric == "rmse" else model.predict_proba
    start = perf_counter()
    pred = np.asarray(predict(X, **(options or {})))
    seconds = perf_counter() - start
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite test predictions")
    if metric == "rmse":
        score = root_mean_squared_error(y, pred)
    else:
        classes = np.asarray(model.classes_)
        if pred.shape != (len(y), len(classes)) or not np.isin(y, classes).all():
            raise ValueError("Unexpected classes on the test fold")
        order = np.argsort(classes)
        if metric == "roc_auc":
            score = roc_auc_score(y == classes[order[1]], pred[:, order[1]])
        elif metric == "log_loss":
            score = log_loss(y, pred[:, order], labels=classes[order])
        else:
            raise ValueError(metric)
    return float(score), seconds


@lru_cache(maxsize=1)
def _load(task_id, cache):
    from .data import load_task

    return load_task(task_id, cache)


def _warmup():
    from sklearn.datasets import make_classification
    from threadpoolctl import threadpool_limits

    from flaml_ensemble import CaruanaAutoML

    X, y = make_classification(n_samples=150, random_state=11)
    with threadpool_limits(1):
        CaruanaAutoML().fit(X, y, max_iter=3)


def _block(task_id, method, count, cache, out, config_id):
    from threadpoolctl import threadpool_limits

    from .data import TASKS

    X, y, splits, fingerprint = _load(task_id, cache)
    name, metric = TASKS[task_id]
    budget = BUDGETS[task_id]
    path = out / config_id / f"{task_id}-{method}-{fingerprint}.json"
    rows = _read_json(path, [])
    if [(r["fold"], r["seed"]) for r in rows] != CASES[: len(rows)]:
        raise ValueError("Unexpected cached case order")
    resumed = len(rows)
    with threadpool_limits(1):
        for fold, seed in CASES[resumed:count]:
            train, test = splits[fold]
            X_train, y_train = X.iloc[train].reset_index(drop=True), y[train]
            model, row = _fit(X_train, y_train, metric, method, seed, budget, rows)
            X_test, y_test = X.iloc[test].reset_index(drop=True), y[test]
            row["score"], row["predict_seconds"] = _evaluate(model, X_test.copy(), y_test, metric)
            if method == "vote":
                row["shared_single_score"], row["shared_single_predict_seconds"] = _evaluate(
                    model, X_test.copy(), y_test, metric, {"strategy": "single"}
                )
                row["auto_score"] = row["score"] if row["strategy"] == "vote" else row["shared_single_score"]
            row.update(fold=fold, seed=seed, train_rows=len(train), test_rows=len(test))
            rows.append(row)
            _write_json(path, rows)
            del model
            if len(rows) % 5 == 0:
                used = sum(r["seconds"] for r in rows)
                print(f"{name} {method} {len(rows)}/{count} fits, {used:.2f} s", flush=True)
    return {
        "task_id": task_id,
        "name": name,
        "metric": metric,
        "method": method,
        "fingerprint": fingerprint,
        "rows": rows[:count],
    }


def _config(workers):
    config = _configuration(workers, "single")
    del config["control"], config["baseline_ensemble"]
    config["settings"] = {k: v for k, v in SETTINGS.items() if k not in ("seed", "max_iter")}
    config.update(
        seeds=list(SEEDS),
        methods=list(METHODS),
        min_trials=MIN_TRIALS,
        max_trials=MAX_TRIALS,
        max_trees=MAX_TREES,
        selection_positions=15,
        max_candidates=50,
        budgets={str(k): v for k, v in BUDGETS.items()},
    )
    for path in (Path(__file__), BUDGET_FILE):
        config["source_sha256"][f"benchmarks/{path.name}"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return config


def main(argv=None):
    for key in THREAD_ENV:
        os.environ[key] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=int, nargs="+", choices=BUDGETS, default=list(BUDGETS))
    parser.add_argument("--cases", type=int, choices=range(1, len(CASES) + 1), default=len(CASES))
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--cache", type=Path, default=Path(".cache/openml"))
    parser.add_argument("--runs", type=Path, default=Path(".cache/timed"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    tasks = list(dict.fromkeys(args.tasks))
    if args.output is None:
        if tasks != list(BUDGETS) or args.cases != len(CASES):
            parser.error("Provide --output for a subset")
        args.output = Path("results/multiseed/runs.json")
    config = _config(args.workers)
    config_id = _digest(config)
    blocks = {}
    jobs = []
    for i, t in enumerate(sorted(tasks, key=lambda x: -BUDGETS[x]["seconds_per_fit"])):
        offset = i % len(METHODS)
        jobs.extend((t, method) for method in METHODS[offset:] + METHODS[:offset])
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"), initializer=_warmup
    ) as pool:
        futures = {
            pool.submit(_block, t, method, args.cases, args.cache, args.runs, config_id): (t, method)
            for t, method in jobs
        }
        for future in as_completed(futures):
            key = futures[future]
            blocks[key] = future.result()
            print(f"Finished {len(blocks)}/{len(jobs)} blocks {key}", flush=True)
    _write_json(
        args.output,
        {
            "configuration": config,
            "configuration_id": config_id,
            "blocks": [blocks[t, m] for t in tasks for m in METHODS],
        },
    )
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
