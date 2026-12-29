"""Run the prescribed OpenML folds with an independent FLAML control."""

import argparse
import hashlib
import json
import multiprocessing
import os
import platform
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from .summary import METHODS, TOLERANCE, summarize

FOLDS = tuple(range(10))
SETTINGS = {
    "max_iter": 15,
    "seed": 42,
    "n_jobs": 1,
    "time_budget": -1,
    "eval_method": "holdout",
    "split_ratio": 0.2,
    "auto_augment": False,
    "allow_label_overlap": False,
    "sample": False,
    "learner_selector": "roundrobin",
    "estimator_list": ["rf", "extra_tree", "lgbm"],
    "retrain_full": True,
    "early_stop": False,
    "use_ray": False,
    "use_spark": False,
    "mlflow_logging": False,
    "verbose": 0,
}
THREAD_ENV = (
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
CONTROLS = {"single": False, "stacking": {"n_jobs": 1}}


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, separators=(",", ":"), allow_nan=False)
            handle.write("\n")
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def _configuration(workers, control):
    root = Path(__file__).resolve().parents[1]
    files = [root / "benchmarks" / name for name in ("run.py", "data.py", "summary.py", "manifest.json")]
    files.extend((root / "flaml_ensemble").glob("**/*.py"))
    sources = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(files)
        if path.is_file()
    }
    packages = (
        "flaml",
        "joblib",
        "liac-arff",
        "lightgbm",
        "numpy",
        "pandas",
        "requests",
        "scikit-learn",
        "scipy",
        "threadpoolctl",
    )
    return {
        "settings": SETTINGS,
        "control": control,
        "baseline_ensemble": CONTROLS[control],
        "thread_environment": dict.fromkeys(THREAD_ENV, "1"),
        "workers": workers,
        "platform": platform.platform(),
        "versions": {"python": platform.python_version()} | {name: version(name) for name in packages},
        "source_sha256": sources,
    }


def _stack_metadata(model):
    from sklearn.ensemble import StackingClassifier, StackingRegressor

    stack = model.model
    if not isinstance(stack, (StackingClassifier, StackingRegressor)) or not hasattr(
        stack, "final_estimator_"
    ):
        raise RuntimeError("FLAML did not fit a native stack")
    return {
        "learners": list(stack.named_estimators_),
        "passthrough": stack.passthrough,
        "meta_learner": type(stack.final_estimator_).__name__,
        "search_metadata_source": "pre_stack_winner",
    }


def _fit_fold(X, y, train, test, metric, baseline, adapter, control="single"):
    import numpy as np
    from sklearn.metrics import log_loss, roc_auc_score, root_mean_squared_error
    from threadpoolctl import threadpool_limits

    settings = SETTINGS | {"task": "regression" if metric == "rmse" else "classification", "metric": metric}
    X_train = X.iloc[train].reset_index(drop=True)
    y_train = y[train]
    seconds = {}
    stack = None
    with threadpool_limits(limits=1):
        for method, model in (("baseline", baseline), ("adapter", adapter)):
            options = settings | {"estimator_list": settings["estimator_list"].copy()}
            if method == "baseline":
                options["ensemble"] = CONTROLS[control]
            fit_X = X_train.copy(deep=True)
            fit_y = y_train.copy()
            start = perf_counter()
            model.fit(fit_X, fit_y, **options)
            seconds[f"{method}_fit"] = perf_counter() - start
            if method == "baseline" and control == "stacking":
                stack = _stack_metadata(model)

        X_test = X.iloc[test].reset_index(drop=True)
        y_test = y[test]
        if metric != "rmse":
            classes = np.unique(y_train)
            if not np.isin(y_test, classes).all():
                raise ValueError("An official test fold has classes missing from its training rows")
        predictions = {}
        scores = {}
        for method in METHODS:
            model = baseline if method == "baseline" else adapter
            options = {} if method == "baseline" else {"strategy": method}
            predict = model.predict if metric == "rmse" else model.predict_proba
            predict_X = X_test.copy(deep=True)
            start = perf_counter()
            prediction = predict(predict_X, **options)
            seconds[f"{method}_predict"] = perf_counter() - start
            prediction = np.asarray(prediction)
            if metric != "rmse":
                model_classes = np.asarray(model.classes_)
                if not np.array_equal(np.sort(model_classes), classes):
                    raise ValueError(f"{method} class metadata differs from the training labels")
                prediction = prediction[:, np.argsort(model_classes)]
            if not np.isfinite(prediction).all():
                raise ValueError(f"{method} produced non-finite predictions")
            predictions[method] = prediction
            if metric == "rmse":
                score = root_mean_squared_error(y_test, prediction)
            elif metric == "roc_auc":
                score = roc_auc_score(y_test == classes[1], prediction[:, 1])
            elif metric == "log_loss":
                score = log_loss(y_test, prediction, labels=classes)
            else:
                raise ValueError(f"Unknown metric {metric!r}")
            if not np.isfinite(score):
                raise ValueError(f"{method} produced a non-finite {metric} score")
            scores[method] = float(score)

    seconds.update(
        adapter_search=adapter.search_seconds_,
        adapter_selection=adapter.selection_seconds_,
        adapter_refit=adapter.refit_seconds_,
    )
    agreement = float(np.max(np.abs(predictions["baseline"] - predictions["single"])))
    unique = len(adapter.members_)
    return {
        "train_rows": len(train),
        "test_rows": len(test),
        "scores": scores,
        "validation_scores": {
            "baseline": 1.0 - baseline.best_loss if metric == "roc_auc" else baseline.best_loss,
            "single": adapter.single_score_,
            "vote": adapter.vote_score_,
        },
        "baseline_agreement": {
            "same_learner": baseline.best_estimator == adapter.best_estimator,
            "same_score": abs(scores["baseline"] - scores["single"]) <= TOLERANCE,
            "same_predictions": agreement <= TOLERANCE,
            "max_abs_prediction_difference": agreement,
        },
        "best_learners": {"baseline": baseline.best_estimator, "single": adapter.best_estimator},
        "same_best_config": baseline.best_config == adapter.automl_.best_config,
        "trials": {"baseline": int(baseline.modelcount), "adapter": int(adapter.n_trials_)},
        **({"baseline_stack": stack} if stack else {}),
        "chosen_strategy": adapter.chosen_strategy_,
        "members": adapter.members_,
        "selection_positions": adapter.selection_positions_,
        "trajectory": adapter.trajectory_,
        "candidate_count": adapter.n_candidates_,
        "repeated_selections": adapter.selection_positions_ - unique,
        "model_counts": {
            "baseline": len(stack["learners"]) if stack else 1,
            "single": 1,
            "vote": unique,
            "auto": unique if adapter.chosen_strategy_ == "vote" else 1,
        },
        "seconds": seconds,
    }


@lru_cache(maxsize=2)
def _task_data(task_id, cache_dir):
    from .data import load_task

    return load_task(task_id, cache_dir)


def _run_job(task_id, fold, metric, cache_dir, fingerprint, control):
    from flaml import AutoML

    from flaml_ensemble import CaruanaAutoML

    X, y, splits, loaded_fingerprint = _task_data(task_id, cache_dir)
    if loaded_fingerprint != fingerprint:
        raise ValueError(f"Data or splits changed for task {task_id} while running the benchmark")
    train, test = splits[fold]
    return _fit_fold(X, y, train, test, metric, AutoML(), CaruanaAutoML(), control)


def _error(exc):
    return {"type": type(exc).__name__, "message": str(exc)}


def _record_result(job, result, error):
    task_id, fold, metric, _, fingerprint, _, run_cache = job
    record_id = _digest([run_cache.name, task_id, fold, fingerprint])
    path = run_cache / f"{record_id}.json"
    previous = _read_json(path, {})
    attempts = previous.get("attempts", 0) + 1
    errors = previous.get("errors", [])
    if error is not None:
        errors.append({"attempt": attempts, **error})
    record = {
        "id": record_id,
        "task_id": task_id,
        "fold": fold,
        "metric": metric,
        "status": "ok" if error is None else "error",
        "attempts": attempts,
        "errors": errors,
        **(result or {}),
    }
    _write_json(path, record)
    print(f"Task {task_id} fold {fold} {record['status']}", flush=True)
    if error is not None:
        print(f"{error['type']}: {error['message']}", file=sys.stderr, flush=True)
    return record


def main(argv=None):
    for key in THREAD_ENV:
        os.environ[key] = "1"
    from .data import TASKS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=int, nargs="+", choices=tuple(TASKS), default=list(TASKS))
    parser.add_argument("--folds", type=int, nargs="+", choices=FOLDS, default=list(FOLDS))
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--control", choices=CONTROLS, default="single")
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/openml"))
    parser.add_argument("--run-cache", type=Path, default=Path(".cache/runs"))
    parser.add_argument(
        "--output", type=Path, help="Defaults to results/benchmark.json or results/stacking.json"
    )
    args = parser.parse_args(argv)
    task_ids = list(dict.fromkeys(args.tasks))
    folds = sorted(set(args.folds))

    output = args.output or Path(
        "results/stacking.json" if args.control == "stacking" else "results/benchmark.json"
    )
    config = _configuration(args.workers, args.control)
    config_id = _digest(config)
    run_cache = args.run_cache.resolve() / config_id
    cache_dir = args.cache_dir.resolve()
    tasks = []
    jobs = []
    records = []
    resumed = 0
    for task_id in task_ids:
        name, metric = TASKS[task_id]
        errors_path = run_cache / f"task-{task_id}-data-errors.json"
        data_errors = _read_json(errors_path, [])
        task = {
            "task_id": task_id,
            "name": name,
            "metric": metric,
            "source": f"https://www.openml.org/t/{task_id}",
            "data_errors": data_errors,
        }
        tasks.append(task)
        try:
            _, _, splits, fingerprint = _task_data(task_id, cache_dir)
            if set(folds).difference(splits):
                raise ValueError(f"Missing official folds for task {task_id}")
        except Exception as exc:  # noqa: BLE001 - record an unavailable task and continue
            error = _error(exc)
            data_errors.append(error)
            _write_json(errors_path, data_errors)
            print(f"Task {task_id} data error: {error['message']}", file=sys.stderr, flush=True)
            records.extend(
                {
                    "id": _digest([config_id, task_id, fold, None]),
                    "task_id": task_id,
                    "fold": fold,
                    "metric": metric,
                    "status": "unavailable",
                }
                for fold in folds
            )
            continue
        task["fingerprint"] = fingerprint
        for fold in folds:
            record_id = _digest([config_id, task_id, fold, fingerprint])
            path = run_cache / f"{record_id}.json"
            previous = _read_json(path, {})
            if previous.get("id") == record_id and previous.get("status") == "ok":
                records.append(previous)
                resumed += 1
            else:
                jobs.append((task_id, fold, metric, cache_dir, fingerprint, args.control, run_cache))

    print(f"Running {len(jobs)} folds with {args.workers} workers, reusing {resumed} records", flush=True)
    if args.workers == 1:
        for job in jobs:
            try:
                result = _run_job(*job[:-1])
            except Exception as exc:  # noqa: BLE001 - isolate failures to an outer fold
                records.append(_record_result(job, None, _error(exc)))
            else:
                records.append(_record_result(job, result, None))
    elif jobs:
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futures = {pool.submit(_run_job, *job[:-1]): job for job in jobs}
            for future in as_completed(futures):
                job = futures[future]
                try:
                    result = future.result()
                except Exception as exc:  # noqa: BLE001 - isolate failures to an outer fold
                    records.append(_record_result(job, None, _error(exc)))
                else:
                    records.append(_record_result(job, result, None))

    records.sort(key=lambda record: (task_ids.index(record["task_id"]), record["fold"]))
    artifact = {
        "schema_version": 1,
        "configuration_id": config_id,
        "configuration": config,
        "data_manifest": "benchmarks/manifest.json",
        "folds": folds,
        "workers": args.workers,
        "tasks": tasks,
        "records": records,
        "summary": summarize(tasks, records, folds),
    }
    _write_json(output, artifact)
    print(f"Wrote {output}", flush=True)
    return int(any(record["status"] != "ok" for record in records))


if __name__ == "__main__":
    raise SystemExit(main())
