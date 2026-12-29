"""Run four independently fitted FLAML procedures on paired official folds."""

import argparse
import hashlib
import math
import multiprocessing
import os
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from threading import Event, Thread
from time import perf_counter
from unittest.mock import patch

from . import timed, validation
from .run import THREAD_ENV, _digest, _error, _write_json

METHODS = (*timed.METHODS, "hybrid")
MAIN_OUTPUT = Path("results/portfolio/main")
SMOKE_OUTPUT = Path("results/portfolio/diagnostics/smoke")
PORTFOLIO_FILE = Path("benchmarks/portfolio/v1.json")
OFFLINE_MANIFEST = Path("results/portfolio/offline/manifest.json")
CHECKPOINTS = Path(".cache/portfolio/runs")
SMOKE_TASKS = {
    -1: ("synthetic-binary", "roc_auc"),
    -2: ("synthetic-multiclass", "log_loss"),
    -3: ("synthetic-regression", "rmse"),
}
PILOT_TASKS = (168350, 359954, 167210)
IDENTITY_FIELDS = (
    "panel",
    "task_id",
    "method",
    "level",
    "fold",
    "seed",
    "data_fingerprint",
    "code_digest",
    "environment_digest",
    "portfolio_digest",
)
TIMING_FIELDS = ("seconds", "search_seconds", "post_seconds", "selection_seconds", "cost_proxy", "candidates")
SCHEMA_VERSION = 1


def _panel(task_id):
    if task_id in SMOKE_TASKS:
        return "synthetic"
    if task_id in validation.TASKS:
        return "later"
    if task_id in timed.BUDGETS:
        return "original"
    raise ValueError(f"Unknown portfolio task {task_id}")


def _tasks(panel):
    if panel == "synthetic":
        return SMOKE_TASKS
    if panel == "later":
        return validation.TASKS
    from .data import TASKS

    return {task: TASKS[task] for task in timed.BUDGETS}


def _budget_entries(panel, level):
    if panel == "original" and level == "original":
        return timed.BUDGETS, (timed.MIN_TRIALS, timed.MAX_TRIALS)
    if panel == "later" and type(level) is int and level in (1, 2, 4):
        return validation.budgets(level), (validation.PANEL["min_trials"], validation.PANEL["max_trials"])
    if panel == "later" and level == "pilot":
        entries = validation.budgets(2)
        return {task: entries[task] for task in PILOT_TASKS}, (9, 18)
    if panel == "synthetic" and level == "smoke":
        pilot = {"single": 0.3, "stack": 0.4, "selection": 0.01, "refit": 0.01}
        return {
            task: {"name": name, "seconds_per_fit": 0.2, "pilot_seconds": pilot}
            for task, (name, _) in SMOKE_TASKS.items()
        }, (6, 9)
    raise ValueError(f"Unknown budget level {level!r} for {panel}")


def _configuration(workers, matrix, portfolio, *, provenance=None, real_pilots=False):
    base = timed._config(workers)
    root = Path(__file__).resolve().parents[1]
    sources = base["source_sha256"]
    paths = [
        Path(__file__),
        root / "benchmarks/PORTFOLIO_PROTOCOL.md",
        root / "benchmarks/validation.py",
        root / "benchmarks/validation_panel.json",
        root / "benchmark-constraints.txt",
        *sorted((root / "flaml_portfolio").glob("*.py")),
    ]
    for path in paths:
        sources[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()

    environment = {name: base[name] for name in ("thread_environment", "workers", "platform", "versions")}
    panels = (
        {"synthetic": ("smoke",)} if matrix == "smoke" else {"original": ("original",), "later": (1, 2, 4)}
    )
    if real_pilots:
        panels["later"] = ("pilot",)
    budgets = {}
    trial_limits = {}
    for panel, levels in panels.items():
        budgets[panel] = {}
        for level in levels:
            entries, limits = _budget_entries(panel, level)
            budgets[panel][str(level)] = {str(task): plan for task, plan in entries.items()}
            trial_limits[panel] = {"min_trials": limits[0], "max_trials": limits[1]}

    return {
        "matrix": matrix,
        "methods": list(METHODS),
        "cases": [list(case) for case in (timed.CASES[:1] if matrix == "smoke" else timed.CASES)],
        "portfolio_digest": portfolio.sha256,
        "source_sha256": sources,
        "code_digest": _digest(sources),
        "environment": environment,
        "environment_digest": _digest(environment),
        "portfolio_source_manifest_sha256": portfolio.source_manifest_sha256,
        "portfolio_grid_sha256": portfolio.grid_sha256,
        "portfolio_builder_revision": portfolio.builder_revision,
        "offline_provenance": provenance,
        "budgets": budgets,
        "trial_limits": trial_limits,
        "settings": {
            "controls": base["settings"],
            "prefix_size": 3,
            "positions": 15,
            "max_members": 3,
            "max_candidates": 50,
            "tree_range": [4, 128],
            "repeat": 0,
            "sample": 0,
        },
        "analysis": {
            "primary_panel": "later",
            "primary_level": 2,
            "score_tolerance": 1e-10,
            "auc_margins": [0.001, 0.005],
            "relative_loss_margins": [0.01, 0.05],
            "task_time_spread": 0.05,
            "panel_time_spread": 0.02,
            "bootstrap_draws": 10000,
            "bootstrap_seed": 701,
            "minimum_positive_seeds": 2,
        },
    }


def _verify_main_artifact(portfolio):
    from .portfolio_data import FOLDS, grid_digest, load_manifest

    offline = _read_record(OFFLINE_MANIFEST)
    if offline is None:
        raise ValueError(f"Missing frozen offline manifest {OFFLINE_MANIFEST}")
    sources = load_manifest()
    build = offline["build"]
    expected = {
        "portfolio_sha256": portfolio.sha256,
        "source_manifest_sha256": portfolio.source_manifest_sha256,
        "grid_sha256": portfolio.grid_sha256,
        "builder_revision": portfolio.builder_revision,
        "seed": portfolio.seed,
        "folds": list(FOLDS),
    }
    recorded = {key: build[key] for key in expected if key != "portfolio_sha256"}
    recorded["portfolio_sha256"] = offline["portfolio_sha256"]
    scores = OFFLINE_MANIFEST.with_name("scores.csv")
    score_digest = hashlib.sha256(scores.read_bytes()).hexdigest()
    if (
        expected != recorded
        or portfolio.source_manifest_sha256 != sources["sha256"]
        or portfolio.grid_sha256 != grid_digest()
        or score_digest != offline["scores_sha256"]
        or offline["trials"] != 24 * len(FOLDS) * len(sources["tasks"])
    ):
        raise ValueError("Pinned portfolio, offline observations, grid or source manifest changed")
    return {
        "manifest_sha256": hashlib.sha256(OFFLINE_MANIFEST.read_bytes()).hexdigest(),
        "scores_sha256": score_digest,
        "trials": offline["trials"],
    }


def _smoke_portfolio():
    from flaml_portfolio.portfolio import KINDS, Point, Portfolio

    def points(kind):
        forest = {"max_leaves": 8, "max_features": 0.6}
        if kind != "regression":
            forest["criterion"] = "gini"
        lgbm = {
            "num_leaves": 8,
            "min_child_samples": 8,
            "learning_rate": 0.1,
            "log_max_bin": 8,
            "colsample_bytree": 1.0,
            "reg_alpha": 1 / 1024,
            "reg_lambda": 1.0,
        }
        return [
            Point.from_dict(learner, params | {"n_estimators": trees})
            for trees in (6, 12, 24, 48, 96)
            for learner, params in (("rf", forest), ("extra_tree", forest), ("lgbm", lgbm))
        ]

    return Portfolio.build(
        by_kind={kind: points(kind) for kind in KINDS},
        source_manifest_sha256="0" * 64,
        grid_sha256="0" * 64,
        builder_revision="synthetic",
        seed=701,
    )


@lru_cache(maxsize=1)
def _load_task(task_id, cache):
    from . import data

    if task_id in SMOKE_TASKS:
        import numpy as np
        from pandas import DataFrame
        from sklearn.datasets import make_classification, make_regression
        from sklearn.model_selection import train_test_split

        options = {"n_samples": 240, "n_features": 10, "random_state": 701}
        if task_id == -3:
            X, y = make_regression(**options)
            stratify = None
        else:
            X, y = make_classification(**options, n_classes=1 - task_id, n_informative=6)
            stratify = y
        train, test = train_test_split(np.arange(len(y)), test_size=0.2, stratify=stratify, random_state=702)
        digest = hashlib.sha256(X.tobytes() + y.tobytes()).hexdigest()
        return DataFrame(X), y, {0: (train, test)}, digest
    if task_id in validation.SOURCES:
        validation.check_panel(data._MANIFEST)
        with patch.dict(data._SOURCES, validation.SOURCES):
            return data.load_task(task_id, cache)
    return data.load_task(task_id, cache)


def case_key(row):
    return _digest({key: row[key] for key in IDENTITY_FIELDS})


def record_digest(row):
    return _digest({key: value for key, value in row.items() if key != "record_sha256"})


def _split_fingerprint(data_fingerprint, fold, train, test):
    import numpy as np

    fingerprint = hashlib.sha256(f"{data_fingerprint}:{fold}:{len(train)}:{len(test)}:".encode())
    fingerprint.update(np.asarray(train, dtype="<i8").tobytes())
    fingerprint.update(np.asarray(test, dtype="<i8").tobytes())
    return fingerprint.hexdigest()


@contextmanager
def _lock(path):
    from fcntl import LOCK_EX, LOCK_NB, flock

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        try:
            flock(handle, LOCK_EX | LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another process is writing {path.parent}") from error
        yield


def _read_record(path):
    from flaml_portfolio.portfolio import _decode

    try:
        raw = _decode(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise TypeError("expected an object")
        return raw
    except FileNotFoundError:
        return None
    except (TypeError, ValueError, UnicodeError) as error:
        raise ValueError(f"Invalid JSON record at {path}: {error}") from error


def _freeze(path, document):
    current = _read_record(path)
    if current is None:
        _write_json(path, document)
    elif current != document:
        raise ValueError(f"Frozen configuration or artifact changed at {path}")


def _history_row(row):
    return {key: row[key] for key in TIMING_FIELDS}


def _recent_vote_timings(history):
    return [row for row in history[-5:] if row["candidates"] > 0]


def _validate_prefix(saved, header, expected, budget):
    if not isinstance(saved, dict) or set(saved) != {"header", "rows"}:
        raise ValueError("Invalid checkpoint record")
    if saved["header"] != header:
        raise ValueError("Checkpoint block identity, configuration or budget changed")
    rows = saved["rows"]
    if not isinstance(rows, list) or len(rows) > len(expected):
        raise ValueError("Checkpoint is longer than the expected case order")
    keys = set()
    history = []
    for row, identity in zip(rows, expected):
        if not isinstance(row, dict) or row.get("record_sha256") != record_digest(row):
            raise ValueError("Corrupt case record")
        key = row.get("key")
        if key in keys:
            raise ValueError(f"Duplicate checkpoint case key {key}")
        keys.add(key)
        if any(
            row.get(field) != identity[field] for field in ("split_fingerprint", "train_rows", "test_rows")
        ):
            raise ValueError("Checkpoint split differs from the official fold")
        if key != identity["key"] or any(row.get(field) != identity[field] for field in IDENTITY_FIELDS):
            raise ValueError("Checkpoint case order or identity changed")
        if row.get("status") not in ("ok", "failed") or any(
            not isinstance(row.get(field), (int, float)) or not math.isfinite(row[field]) or row[field] < 0
            for field in TIMING_FIELDS
        ):
            raise ValueError("Invalid case record timing or status")
        target = timed.allowance(budget["seconds_per_fit"], history)
        if row.get("target_seconds") != target:
            raise ValueError("Checkpoint timing account differs from its prefix")
        history.append(_history_row(row))
    return rows


@contextmanager
def _peak_rss():
    """Sample peak resident bytes in this process only during one fit."""
    page_size = os.sysconf("SC_PAGE_SIZE")
    stopped = Event()
    peak = [0]
    with Path("/proc/self/statm").open(encoding="ascii") as rss:

        def sample():
            rss.seek(0)
            peak[0] = max(peak[0], int(rss.readline().split()[1]) * page_size)

        def collect():
            while not stopped.wait(0.005):
                sample()

        sample()
        monitor = Thread(target=collect, name="fit-rss", daemon=True)
        monitor.start()
        try:
            yield peak
        finally:
            stopped.set()
            monitor.join()
            sample()


def _config_id(learner, config):
    from flaml_portfolio.portfolio import Point

    return Point.from_dict(learner, config).id


def _members(model):
    return [
        {
            "trial_id": member["trial_id"],
            "learner": member["learner"],
            "config_id": _config_id(member["learner"], member["config"]),
            "count": member["count"],
            "weight": member["weight"],
            "score": member["score"],
        }
        for member in model.members_
    ]


def _fit_model(X, y, metric, method, seed, budget, history, portfolio):
    if method != "hybrid":
        recent = _recent_vote_timings(history)
        # A failed vote has no selection cost estimate, but its elapsed time
        # still counts toward the allowance. Reuse the controller's stop rule.
        original_reserve = timed.reserve

        def reserve(name, pilot, preceding, n_trials, cost):
            usable = recent if name == "vote" else [row for row in preceding if row["post_seconds"] > 0]
            return original_reserve(name, pilot, usable, n_trials, cost)

        with patch.multiple(
            timed, MIN_TRIALS=budget["min_trials"], MAX_TRIALS=budget["max_trials"], reserve=reserve
        ):
            model, stats = timed._fit(X, y, metric, method, seed, budget, history)
        if method == "vote":
            stats["members"] = _members(model)
            stats["extra_refit_seconds"] = stats.pop("refit_seconds")
            del stats["weights"], stats["learners"]
        search = model.automl_ if method == "vote" else model
        stats.update(
            config_id=_config_id(stats["learner"], search.best_config),
            cfo_trials=stats["trials"],
            native_refit_seconds=max(
                0.0,
                stats["post_seconds"]
                - stats.get("selection_seconds", 0.0)
                - stats.get("extra_refit_seconds", 0.0),
            ),
        )
        return model, stats

    from flaml_portfolio._search import Budget
    from flaml_portfolio.automl import PortfolioAutoML

    target = timed.allowance(budget["seconds_per_fit"], history)
    recent = _recent_vote_timings(history)

    def tail(trials):
        return timed.reserve("vote", budget["pilot_seconds"], recent, trials, 0.0)

    task = "regression" if metric == "rmse" else "classification"
    model = PortfolioAutoML(portfolio=portfolio).fit(
        X,
        y,
        task=task,
        metric=metric,
        seed=seed,
        max_iter=budget["max_trials"],
        _budget=Budget(target=target, minimum=budget["min_trials"], reserve=tail),
    )
    phases = model.timings_
    starts = [
        {
            "trial_id": trial["trial_id"],
            "learner": trial["learner"],
            "queue_position": trial["queue_position"],
            "requested_id": _config_id(trial["learner"], trial["requested"]),
            "dispatched_id": _config_id(trial["learner"], trial["dispatched"]),
            "effective_id": _config_id(trial["learner"], trial["effective"]),
            "valid": trial["valid"],
        }
        for trial in model.trial_log_
        if trial["phase"] == "portfolio"
    ]
    skipped = list(model.skipped_starts_)
    stats = {
        "target_seconds": target,
        "seconds": phases["total_seconds"],
        "search_seconds": phases["search_seconds"],
        "post_seconds": phases["total_seconds"] - phases["search_seconds"],
        "native_refit_seconds": phases["native_refit_seconds"],
        "selection_seconds": phases["selection_seconds"],
        "extra_refit_seconds": phases["extra_refit_seconds"],
        "cost_proxy": 0.0,
        "trials": model.n_trials_,
        "portfolio_trials": model.n_starts_,
        "cfo_trials": model.n_trials_ - model.n_starts_,
        "candidates": model.n_candidates_,
        "strategy": model.chosen_strategy_,
        "fallback_reason": model.fallback_reason_,
        "learner": model.best_estimator,
        "config_id": _config_id(model.best_estimator, model.automl_.best_config),
        "validation_single": model.single_score_,
        "validation_vote": model.vote_score_,
        "positions": model.selection_positions_,
        "trajectory": model.trajectory_,
        "members": _members(model),
        "starts": {
            "planned": len(starts) + len(skipped),
            "dispatched": len(starts),
            "accepted": sum(r["valid"] for r in starts),
            "skipped": len(skipped),
            "events": starts,
            "skipped_ids": skipped,
        },
    }
    return model, stats


def _score_predictions(pred, y, metric, classes=None):
    import numpy as np
    from sklearn.metrics import log_loss, roc_auc_score, root_mean_squared_error

    if not np.isfinite(pred).all():
        raise ValueError("Non-finite test predictions")
    if metric == "rmse":
        if pred.shape != y.shape:
            raise ValueError("Regression prediction shape does not match test labels")
        return float(root_mean_squared_error(y, pred))
    classes = np.asarray(classes)
    if pred.shape != (len(y), len(classes)) or not np.isin(y, classes).all():
        raise ValueError("Unexpected classes on the test fold")
    if np.any(pred < 0) or not np.allclose(pred.sum(axis=1), 1.0, rtol=1e-6, atol=1e-8):
        raise ValueError("Invalid test probabilities")
    order = np.argsort(classes)
    if metric == "roc_auc":
        return float(roc_auc_score(y == classes[order[1]], pred[:, order[1]]))
    return float(log_loss(y, pred[:, order], labels=classes[order]))


def _constant_score(y_train, y_test, metric):
    import numpy as np

    if metric == "rmse":
        return _score_predictions(np.full(y_test.shape, np.mean(y_train)), y_test, metric)
    classes, counts = np.unique(y_train, return_counts=True)
    prior = np.broadcast_to(counts / counts.sum(), (len(y_test), len(classes)))
    return _score_predictions(prior, y_test, metric, classes)


def _predict(model, X, metric, options=None):
    import numpy as np

    predict = model.predict if metric == "rmse" else model.predict_proba
    start = perf_counter()
    result = np.asarray(predict(X, **(options or {})))
    return result, perf_counter() - start


def _predict_score(model, X, y, metric, options=None, *, repeat=False):
    import numpy as np

    first, elapsed = _predict(model, X, metric, options)
    score = _score_predictions(first, y, metric, getattr(model, "classes_", None))
    warm = None
    if repeat:
        repeated, warm = _predict(model, X, metric, options)
        if not np.array_equal(first, repeated):
            raise ValueError("Repeated predictions changed on the same batch")
    return score, elapsed, warm


def _model_size(model, method, strategy):
    fitted = getattr(model, "automl_", model)
    if method == "vote" or (method == "hybrid" and strategy == "vote"):
        estimator = fitted.vote
    else:
        estimator = getattr(fitted, "model", fitted)
    return len(pickle.dumps(estimator, protocol=pickle.HIGHEST_PROTOCOL))


def _run_case(X, y, train, test, metric, method, seed, budget, history, portfolio, *, train_only):
    X_train, y_train = X.iloc[train].reset_index(drop=True), y[train]
    target = timed.allowance(budget["seconds_per_fit"], history)
    row = {
        **dict.fromkeys(TIMING_FIELDS, 0),
        "status": "ok",
        "error": None,
        "target_seconds": target,
        "native_refit_seconds": 0.0,
        "extra_refit_seconds": 0.0,
        "overrun_seconds": 0.0,
        "trials": 0,
        "portfolio_trials": 0,
        "cfo_trials": 0,
        "positions": 0,
        "trajectory": [],
        "members": [],
        "starts": None,
        "stack": None,
        "strategy": None,
        "fallback_reason": None,
        "learner": None,
        "config_id": None,
        "validation_single": None,
        "validation_vote": None,
        "score": None,
        "shared_single_score": None,
        "auto_score": None,
        "openml_fallback_score": None,
        "predict_seconds": None,
        "warm_predict_seconds": None,
        "shared_single_predict_seconds": None,
        "model_bytes": None,
    }
    with _peak_rss() as peak:
        start = perf_counter()
        try:
            model, stats = _fit_model(X_train, y_train, metric, method, seed, budget, history, portfolio)
        except Exception as error:  # noqa: BLE001 - record each failed fit and charge its elapsed time
            elapsed = perf_counter() - start
            row.update(
                status="failed",
                error={"phase": "fit", **_error(error)},
                seconds=elapsed,
                search_seconds=elapsed,
            )
        else:
            row.update(stats)
    row["peak_memory_bytes"] = peak[0]
    row["overrun_seconds"] = max(0.0, row["seconds"] - target)
    if train_only:
        return row

    X_test, y_test = X.iloc[test].reset_index(drop=True), y[test]
    row["openml_fallback_score"] = _constant_score(y_train, y_test, metric)
    if row["status"] == "failed":
        return row
    try:
        row["model_bytes"] = _model_size(model, method, row["strategy"])
        if row["strategy"] is None:
            row["strategy"] = method
        options = {"strategy": "vote"} if method == "vote" else None
        row["score"], row["predict_seconds"], row["warm_predict_seconds"] = _predict_score(
            model, X_test, y_test, metric, options, repeat=True
        )
        if method == "vote":
            row["shared_single_score"], row["shared_single_predict_seconds"], _ = _predict_score(
                model, X_test, y_test, metric, {"strategy": "single"}
            )
            row["auto_score"] = row["score"] if row["strategy"] == "vote" else row["shared_single_score"]
        if method == "hybrid":
            row["shared_single_score"], row["shared_single_predict_seconds"], _ = _predict_score(
                model.automl_, X_test, y_test, metric
            )
    except Exception as error:  # noqa: BLE001 - retain attempted fits whose estimator fails at prediction
        row.update(status="failed", error={"phase": "prediction", **_error(error)}, score=None)
    return row


def run_block(
    task_id, method, level, *, cases, cache, output, portfolio=None, configuration=None, train_only=False
):
    """Fit or resume one sequential task, method and budget account."""
    from threadpoolctl import threadpool_limits

    from flaml_portfolio.portfolio import load_portfolio

    panel = _panel(task_id)
    if method not in METHODS:
        raise ValueError(f"Unknown method {method}")
    if train_only and panel != "synthetic" and (task_id not in PILOT_TASKS or level != "pilot"):
        raise ValueError("The training-only pilot is reserved for prespecified smoke tasks")
    if level == "pilot" and not train_only:
        raise ValueError("A training-only pilot cannot score outer rows")
    if portfolio is None:
        portfolio = _smoke_portfolio() if panel == "synthetic" else load_portfolio(PORTFOLIO_FILE)
    matrix = "smoke" if panel == "synthetic" or train_only else "main"
    output = Path(output)
    if matrix == "smoke" and output.resolve().is_relative_to(MAIN_OUTPUT.resolve()):
        raise ValueError("Smoke checkpoints must use a separate directory from the main matrix")
    if configuration is None:
        configuration = _configuration(1, matrix, portfolio, real_pilots=train_only and panel == "later")
    if configuration["matrix"] != matrix or configuration["portfolio_digest"] != portfolio.sha256:
        raise ValueError("Configuration and portfolio artifact do not agree")
    allowed = [(0, 701)] if train_only else [tuple(case) for case in configuration["cases"]]
    cases = [tuple(case) for case in cases]
    if not cases or len(cases) != len(set(cases)) or cases != allowed[: len(cases)]:
        raise ValueError("Unexpected case order")
    name, metric = _tasks(panel)[task_id]
    limits = configuration["trial_limits"][panel]
    _budget_entries(panel, level)
    budget = configuration["budgets"][panel][str(level)][str(task_id)] | limits
    X, y, splits, fingerprint = _load_task(task_id, Path(cache))
    config_id = _digest(configuration)
    identity = {
        "panel": panel,
        "task_id": task_id,
        "method": method,
        "level": level,
        "data_fingerprint": fingerprint,
        **{key: configuration[key] for key in ("code_digest", "environment_digest", "portfolio_digest")},
    }
    header = {
        **identity,
        "name": name,
        "metric": metric,
        **limits,
        "nominal_seconds": budget["seconds_per_fit"],
        "configuration_id": config_id,
        "train_only": train_only,
    }
    expected = []
    for fold, seed in cases:
        train, test = splits[fold]
        case = {
            **identity,
            "fold": fold,
            "seed": seed,
            "train_rows": len(train),
            "test_rows": len(test),
            "split_fingerprint": _split_fingerprint(fingerprint, fold, train, test),
        }
        expected.append(case | {"key": case_key(case)})

    suffix = "-pilot" if train_only else ""
    checkpoint = output / f"{panel}-{task_id}-{level}-{method}{suffix}.json"
    with _lock(checkpoint.with_suffix(".lock")), threadpool_limits(1):
        saved = _read_record(checkpoint)
        rows = [] if saved is None else _validate_prefix(saved, header, expected, budget)
        if len(rows) > len(cases):
            raise ValueError("Checkpoint is longer than the requested case prefix")
        history = [_history_row(row) for row in rows]
        for case in expected[len(rows) : len(cases)]:
            fold, seed = case["fold"], case["seed"]
            train, test = splits[fold]
            row = case | _run_case(
                X, y, train, test, metric, method, seed, budget, history, portfolio, train_only=train_only
            )
            row["record_sha256"] = record_digest(row)
            rows.append(row)
            history.append(_history_row(row))
            _write_json(checkpoint, {"header": header, "rows": rows})
            if row["status"] == "failed":
                print(f"{panel} {name} {level} {method} fold {fold} seed {seed}: {row['error']}", flush=True)
            if len(rows) % 5 == 0 or len(rows) == len(cases):
                used = sum(visit["seconds"] for visit in history)
                print(
                    f"{panel} {name} {level} {method} {len(rows)}/{len(cases)} fits, {used:.2f} s", flush=True
                )
    return {**header, "rows": rows}


def _jobs(configuration, cells):
    jobs = []
    for panel, level in cells:
        for index, task in enumerate(_tasks(panel)):
            offset = (index + (level if type(level) is int else 0)) % len(METHODS)
            ordered = METHODS[offset:] + METHODS[:offset]
            entries = configuration["budgets"][panel][str(level)]
            seconds = entries[str(task)]["seconds_per_fit"]
            jobs.extend((seconds, task, method, level) for method in ordered)
    return [(task, method, level) for _, task, method, level in sorted(jobs, key=lambda job: -job[0])]


def _run_jobs(pool, jobs, args, configuration, portfolio, *, train_only=False):
    cases = [(0, 701)] if train_only else configuration["cases"]
    futures = {
        pool.submit(
            run_block,
            task,
            method,
            level,
            cases=cases,
            cache=args.cache,
            output=args.checkpoints,
            configuration=configuration,
            portfolio=portfolio,
            train_only=train_only,
        ): (task, method, level)
        for task, method, level in jobs
    }
    blocks = {}
    for future in as_completed(futures):
        key = futures[future]
        blocks[key] = future.result()
        print(f"Finished {len(blocks)}/{len(jobs)} blocks: {key}", flush=True)
    return sorted(
        blocks.values(), key=lambda row: (row["panel"], row["task_id"], str(row["level"]), row["method"])
    )


def _write_matrix(path, configuration, stage, blocks, **extra):
    _write_json(
        path,
        {
            "schema_version": SCHEMA_VERSION,
            "matrix": configuration["matrix"],
            "stage": stage,
            "configuration": configuration,
            "configuration_id": _digest(configuration),
            "blocks": blocks,
            **extra,
        },
    )
    print(f"Wrote {path}", flush=True)


def main(argv=None):
    from flaml_portfolio.portfolio import load_portfolio

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", choices=("main", "smoke"), default="main")
    parser.add_argument("--stage", choices=("all", "primary"), default="all")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--cache", type=Path, default=Path(".cache/openml"))
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--portfolio", type=Path)
    args = parser.parse_args(argv)
    smoke = args.matrix == "smoke"
    if smoke and args.stage != "all":
        parser.error("--stage primary is only available for the main matrix")
    if not smoke and args.portfolio is not None and args.portfolio.resolve() != PORTFOLIO_FILE.resolve():
        parser.error("The main matrix requires the pinned benchmarks/portfolio/v1.json")
    if args.output is None:
        args.output = SMOKE_OUTPUT if smoke else MAIN_OUTPUT
    if args.checkpoints is None:
        args.checkpoints = CHECKPOINTS / args.matrix
    if smoke and any(
        path.resolve().is_relative_to(MAIN_OUTPUT.resolve()) for path in (args.output, args.checkpoints)
    ):
        parser.error("Smoke files must use a separate directory from the main matrix")
    if args.output.resolve() == args.checkpoints.resolve():
        parser.error("Use separate output and checkpoint directories")
    for name in THREAD_ENV:
        os.environ[name] = "1"
    if smoke and args.portfolio is None:
        portfolio = _smoke_portfolio()
    else:
        portfolio = load_portfolio(args.portfolio or PORTFOLIO_FILE)
    real_pilots = smoke and args.portfolio is not None
    provenance = _verify_main_artifact(portfolio) if not smoke else None
    configuration = _configuration(
        args.workers, args.matrix, portfolio, provenance=provenance, real_pilots=real_pilots
    )
    with _lock(args.output / ".runner.lock"), _lock(args.checkpoints / ".runner.lock"):
        _freeze(args.checkpoints / "frozen.json", configuration)
        _freeze(args.output / "frozen.json", configuration)
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=timed._warmup,
        ) as pool:
            if smoke:
                tasks = PILOT_TASKS if real_pilots else SMOKE_TASKS
                level = "pilot" if real_pilots else "smoke"
                pilots = _run_jobs(
                    pool,
                    [(task, "hybrid", level) for task in tasks],
                    args,
                    configuration,
                    portfolio,
                    train_only=True,
                )
                blocks = _run_jobs(
                    pool, _jobs(configuration, [("synthetic", "smoke")]), args, configuration, portfolio
                )
                _write_matrix(args.output / "runs.json", configuration, "complete", blocks, pilots=pilots)
                failed = [row for block in blocks + pilots for row in block["rows"] if row["status"] != "ok"]
                if failed:
                    raise RuntimeError(
                        f"{len(failed)} synthetic fits failed; see {args.output / 'runs.json'}"
                    )
                return

            primary = _run_jobs(pool, _jobs(configuration, [("later", 2)]), args, configuration, portfolio)
            _write_matrix(args.output / "primary-runs.json", configuration, "primary", primary)
            if args.stage == "all":
                other = _jobs(configuration, [("original", "original"), ("later", 1), ("later", 4)])
                blocks = primary + _run_jobs(pool, other, args, configuration, portfolio)
                _write_matrix(args.output / "runs.json", configuration, "complete", blocks)


if __name__ == "__main__":
    main()
