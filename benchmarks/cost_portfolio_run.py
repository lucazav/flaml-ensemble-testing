"""Run independent Caruana votes with three initializations under equal time allowances."""

import argparse
import hashlib
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

from . import portfolio_run as shared
from . import timed
from .ablation_run import write_archive
from .run import THREAD_ENV, _digest, _error, _write_json

ROOT = Path(__file__).resolve().parents[1]
MAIN = Path("results/cost_portfolio/main")
CACHE = Path(".cache/cost_portfolio")
METHODS = ("cfo", "v1", "cost")
SCHEMA_VERSION = 1
BENCHMARK_FILES = (
    "benchmarks/COST_PORTFOLIO_PROTOCOL.md",
    "benchmarks/ablation_run.py",
    "benchmarks/cost_portfolio_build.py",
    "benchmarks/cost_portfolio_fit.py",
    "benchmarks/cost_portfolio_run.py",
    "benchmarks/portfolio_build.py",
    "benchmarks/portfolio_data.py",
)


def _artifacts():
    from flaml_portfolio import load_portfolio

    from .cost_portfolio_build import ARTIFACT

    return {"cfo": None, "v1": load_portfolio(ROOT / shared.PORTFOLIO_FILE), "cost": load_portfolio(ARTIFACT)}


def configuration(workers, smoke=False):
    """Fingerprint artifact, development evidence, hardware environment and measured code."""
    from .cost_portfolio_build import verify_artifact

    portfolios = _artifacts()
    provenance = {
        "v1": shared._verify_main_artifact(portfolios["v1"]),
        "cost": verify_artifact(),
    }
    matrix = "smoke" if smoke else "main"
    config = shared._configuration(workers, matrix, portfolios["v1"], provenance=provenance)
    sources = config["source_sha256"]
    for name in BENCHMARK_FILES:
        sources[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    config["code_digest"] = _digest(sources)
    config["methods"] = list(METHODS)
    config["portfolio_digests"] = {
        name: portfolio.sha256 if portfolio else None for name, portfolio in portfolios.items()
    }
    config["portfolio_digest"] = _digest(config["portfolio_digests"])
    for limit in config["trial_limits"].values():
        limit["min_trials"] = 3
    config["settings"] = {
        "search": config["settings"]["controls"],
        "hpo_method": "cfo",
        "portfolio_prefix": 3,
        "selector": "original_caruana",
        "positions": 15,
        "max_candidates": 50,
        "tree_range": [4, 128],
        "repeat": 0,
        "sample": 0,
    }
    return config


def jobs(config):
    """Rotate methods within each task and prioritize longer accounts."""
    ordered = []
    for panel, levels in config["budgets"].items():
        tasks = shared._tasks(panel)
        for level, budgets in levels.items():
            level_value = int(level) if level.isdecimal() else level
            for index, task in enumerate(tasks):
                offset = (index + (level_value if type(level_value) is int else 0)) % len(METHODS)
                methods = METHODS[offset:] + METHODS[:offset]
                seconds = budgets[str(task)]["seconds_per_fit"]
                ordered.extend((seconds, task, method, level_value) for method in methods)
    ordered.sort(key=lambda job: (job[3] != 2, -job[0]))
    return [(task, method, level) for _, task, method, level in ordered]


def _predict_outputs(model, X, y, metric):
    score, elapsed, warm = shared._predict_score(model, X, y, metric, {"strategy": "vote"}, repeat=True)
    stats = {
        "score": score,
        "predict_seconds": elapsed,
        "warm_predict_seconds": warm,
        "shared_single_score": None,
        "shared_single_predict_seconds": None,
        "auto_score": None,
        "model_bytes": None,
    }
    single, single_elapsed, _ = shared._predict_score(model, X, y, metric, {"strategy": "single"})
    stats.update(
        shared_single_score=single,
        shared_single_predict_seconds=single_elapsed,
        auto_score=score if model.chosen_strategy_ == "vote" else single,
    )
    stats["model_bytes"] = shared._model_size(model, "vote", "vote")
    return stats


def _run_case(X, y, train, test, *, metric, seed, starts, budget, history, train_only=False):
    from .cost_portfolio_fit import fit

    X_train, y_train = X.iloc[train].reset_index(drop=True), y[train]
    target = timed.allowance(budget["seconds_per_fit"], history)
    row = {
        **dict.fromkeys(shared.TIMING_FIELDS, 0),
        "status": "ok",
        "error": None,
        "target_seconds": target,
        "native_refit_seconds": 0.0,
        "extra_refit_seconds": 0.0,
        "trials": 0,
        "portfolio_trials": 0,
        "cfo_trials": 0,
        "positions": 0,
        "trajectory": [],
        "members": [],
        "starts": None,
        "learner": None,
        "strategy": None,
        "fallback_reason": None,
        "validation_single": None,
        "validation_vote": None,
        "config_id": None,
        "openml_fallback_score": None,
        "score": None,
        "auto_score": None,
        "shared_single_score": None,
        "predict_seconds": None,
        "warm_predict_seconds": None,
        "shared_single_predict_seconds": None,
        "model_bytes": None,
    }
    with shared._peak_rss() as peak:
        started = perf_counter()
        try:
            model, stats = fit(
                X_train, y_train, metric=metric, seed=seed, starts=starts, budget=budget, history=history
            )
        except Exception as error:  # noqa: BLE001 - preserve every planned case and its observed cost.
            elapsed = perf_counter() - started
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
    row["openml_fallback_score"] = shared._constant_score(y_train, y_test, metric)
    if row["status"] == "ok":
        try:
            row.update(_predict_outputs(model, X_test, y_test, metric))
        except Exception as error:  # noqa: BLE001 - keep failed predictions in the audit denominator.
            row.update(status="failed", error={"phase": "prediction", **_error(error)})
    return row


def run_block(task, method, level, *, config, portfolio, cache, checkpoints):
    """Fit or resume one independent time account."""
    from threadpoolctl import threadpool_limits

    if config["portfolio_digests"][method] != (portfolio.sha256 if portfolio else None):
        raise ValueError(f"Incorrect portfolio for {method}")
    panel = shared._panel(task)
    name, metric = shared._tasks(panel)[task]
    kind = {"roc_auc": "binary", "log_loss": "multiclass", "rmse": "regression"}[metric]
    starts = portfolio.starts(kind, 3) if portfolio else {}
    budget = config["budgets"][panel][str(level)][str(task)] | config["trial_limits"][panel]
    X, y, splits, fingerprint = shared._load_task(task, cache)
    identity = {
        "panel": panel,
        "task_id": task,
        "method": method,
        "level": level,
        "data_fingerprint": fingerprint,
        **{key: config[key] for key in ("code_digest", "environment_digest", "portfolio_digest")},
    }
    header = identity | {
        "name": name,
        "metric": metric,
        "nominal_seconds": budget["seconds_per_fit"],
        "min_trials": budget["min_trials"],
        "max_trials": budget["max_trials"],
        "configuration_id": _digest(config),
        "train_only": False,
    }
    expected = []
    for fold, seed in config["cases"]:
        train, test = splits[fold]
        case = identity | {
            "fold": fold,
            "seed": seed,
            "train_rows": len(train),
            "test_rows": len(test),
            "split_fingerprint": shared._split_fingerprint(fingerprint, fold, train, test),
        }
        expected.append(case | {"key": shared.case_key(case)})

    file = checkpoints / f"{panel}-{task}-{level}-{method}.json"
    with shared._lock(file.with_suffix(".lock")), threadpool_limits(1):
        previous = shared._read_record(file)
        rows = [] if previous is None else shared._validate_prefix(previous, header, expected, budget)
        history = [shared._history_row(row) for row in rows]
        for case in expected[len(rows) :]:
            train, test = splits[case["fold"]]
            row = case | _run_case(
                X,
                y,
                train,
                test,
                metric=metric,
                seed=case["seed"],
                starts=starts,
                budget=budget,
                history=history,
            )
            row["record_sha256"] = shared.record_digest(row)
            rows.append(row)
            history.append(shared._history_row(row))
            _write_json(file, {"header": header, "rows": rows})
            if row["status"] == "failed":
                print(
                    f"{panel} {name} {method} {level} fold {case['fold']} seed {case['seed']} {row['error']}",
                    flush=True,
                )
            if len(rows) % 5 == 0 or len(rows) == len(expected):
                print(
                    f"{panel} {name} {method} {level} {len(rows)}/{len(expected)} fits, "
                    f"{sum(r['seconds'] for r in history):.2f}s",
                    flush=True,
                )
    return header | {"rows": rows}


def _verify_portfolios(config, portfolios):
    observed = {name: portfolio.sha256 if portfolio else None for name, portfolio in portfolios.items()}
    if observed != config["portfolio_digests"]:
        raise ValueError("An artifact changed after freezing the run")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cache", type=Path, default=Path(".cache/openml"))
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    output = args.output or (CACHE / "smoke" if args.smoke else MAIN)
    checkpoints = args.checkpoints or CACHE / ("smoke-checkpoints" if args.smoke else "main-checkpoints")
    if args.smoke and any(p.resolve().is_relative_to(MAIN.resolve()) for p in (output, checkpoints)):
        parser.error("Use separate locations for smoke data")
    if output.resolve() == checkpoints.resolve():
        parser.error("Use separate output and checkpoint directories")
    for name in THREAD_ENV:
        os.environ[name] = "1"
    config = configuration(args.workers, args.smoke)
    portfolios = _artifacts()
    _verify_portfolios(config, portfolios)
    with shared._lock(output / ".runner.lock"), shared._lock(checkpoints / ".runner.lock"):
        shared._freeze(output / "frozen.json", config)
        shared._freeze(checkpoints / "frozen.json", config)
        scheduled = jobs(config)
        blocks = []
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=timed._warmup,
        ) as pool:
            futures = [
                pool.submit(
                    run_block,
                    task,
                    method,
                    level,
                    config=config,
                    portfolio=portfolios[method],
                    cache=args.cache,
                    checkpoints=checkpoints,
                )
                for task, method, level in scheduled
            ]
            for index, future in enumerate(as_completed(futures), 1):
                block = future.result()
                blocks.append(block)
                print(
                    f"{index}/{len(scheduled)} blocks. {block['panel']} {block['name']} {block['method']} {block['level']}",
                    flush=True,
                )
        blocks.sort(key=lambda b: (b["panel"], b["task_id"], str(b["level"]), b["method"]))
        write_archive(
            output / "runs.json.gz",
            {"configuration": config, "configuration_id": _digest(config), "blocks": blocks},
        )
        failures = sum(row["status"] != "ok" for b in blocks for row in b["rows"])
        print(f"Wrote {sum(len(b['rows']) for b in blocks)} fits including {failures} failures", flush=True)
        if args.smoke and failures:
            raise RuntimeError("Investigate failed smoke fits before launching the benchmark")


if __name__ == "__main__":
    main()
