"""Audit and report the cost-constrained Caruana warm-start experiment."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from math import inf, nextafter
from os.path import relpath
from pathlib import Path

from benchmarks import portfolio_run, timed
from benchmarks.portfolio_report import (
    METRICS,
    PANEL_SPREAD,
    ROW_FIELDS,
    TASK_SPREAD,
    _audit_member_weights,
    _audit_starts,
    _audit_timing,
    _available,
    _bootstrap,
    _counts,
    _delta,
    _fold_mean,
    _hash,
    _impact_counts,
    _interval,
    _metric_result,
    _nonnegative,
    _num,
    _pct,
    _quantiles,
    _score_value,
    _table,
    _task_pair,
    _write_pairs,
    _wtl,
)
from benchmarks.run import _digest, _write_json
from benchmarks.summary import TOLERANCE, _direction, _ranks
from flaml_portfolio.portfolio import LEARNERS, load_portfolio

ROOT = Path(__file__).resolve().parents[1]
MAIN_OUTPUT = Path("results/cost_portfolio/main")
PRIMARY = ("later", "2")
CELL_ORDER = (
    ("later", "2"),
    ("original", "original"),
    ("later", "1"),
    ("later", "4"),
    ("synthetic", "smoke"),
)
METHODS = ("cfo", "v1", "cost")
LABELS = {"cfo": "CFO", "v1": "Current", "cost": "Cost-constrained"}
COMPARISONS = (("cost", "v1"), ("cost", "cfo"), ("v1", "cfo"))
KIND = dict(zip(METRICS, ("binary", "multiclass", "regression")))
PARTITION_FIELDS = (
    "data_fingerprint",
    "split_fingerprint",
    "train_rows",
    "test_rows",
    "openml_fallback_score",
)
ACCOUNTS = (
    "seconds",
    "target_seconds",
    "search_seconds",
    "post_seconds",
    "selection_seconds",
    "native_refit_seconds",
    "extra_refit_seconds",
    "overrun_seconds",
)
RESOURCES = ("members", "model_bytes", "peak_memory_bytes", "predict_seconds", "warm_predict_seconds")
TRIALS = ("trials", "portfolio_trials", "cfo_trials", "candidates")


def _reference_partitions():
    """Use the recorded official partitions from the audited predecessor."""
    previous = ROOT / portfolio_run.MAIN_OUTPUT
    raw = json.loads((previous / "runs.json").read_text(encoding="utf-8"))
    summary = json.loads((previous / "summary.json").read_text(encoding="utf-8"))
    if summary["raw_sha256"] != _digest(raw):
        raise ValueError("The predecessor’s official fold reference differs from its audited summary")
    return {
        (block["task_id"], row["fold"]): tuple(row[field] for field in PARTITION_FIELDS)
        for block in raw["blocks"]
        if block["method"] == "single"
        for row in block["rows"]
    }


def _audit_config(raw):
    from benchmarks import cost_portfolio_run as runner

    cfg = raw["configuration"]
    matrix = cfg["matrix"]
    workers = cfg["environment"]["workers"]
    if (
        matrix not in ("main", "smoke")
        or type(workers) is not int
        or workers not in range(1, 5)
        or raw["configuration_id"] != _digest(cfg)
        or cfg["environment_digest"] != _digest(cfg["environment"])
    ):
        raise ValueError("Invalid run matrix, worker count or configuration identity")
    if raw.get("matrix", matrix) != matrix or raw.get("schema_version", 1) != 1:
        raise ValueError("Raw result disagrees with its configuration")
    expected = runner.configuration(workers, smoke=matrix == "smoke")
    non_environment = set(expected) - {"environment", "environment_digest"}
    if set(expected) != set(cfg) or any(cfg[field] != expected[field] for field in non_environment):
        raise ValueError("Source, artifact, budget or case schedule differs from the frozen configuration")
    environment = cfg["environment"]
    if (
        environment.keys() != expected["environment"].keys()
        or environment["thread_environment"] != expected["environment"]["thread_environment"]
        or environment["versions"].keys() != expected["environment"]["versions"].keys()
        or environment["versions"]["flaml"] != "3.1.0"
    ):
        raise ValueError("Invalid execution environment or thread limits")
    return cfg, runner.jobs(cfg)


def _audit_prediction(row, metric):
    if (
        not _score_value(row["score"], metric)
        or any(not _nonnegative(row[field]) for field in ("predict_seconds", "warm_predict_seconds"))
        or type(row["model_bytes"]) is not int
        or row["model_bytes"] <= 0
    ):
        raise ValueError("Invalid outer score, inference time or model size")
    native = row.get("shared_single_score")
    automatic = row.get("auto_score")
    if native is not None and not _score_value(native, metric):
        raise ValueError("Invalid outer score for the native winner")
    if automatic is not None:
        improve = _direction(metric) * (row["validation_vote"] - row["validation_single"]) > (
            1e-15 + 1e-14 * abs(row["validation_single"])
        )
        expected = row["score"] if improve else native
        if not _score_value(automatic, metric) or automatic != expected:
            raise ValueError("Automatic diagnostic differs from the validation gate")


def _validation_score(value, metric):
    # ROC integration can round a perfect validation score one ULP above one.
    return _score_value(value, metric) or (metric == "roc_auc" and value == nextafter(1.0, inf))


def _audit_case(row, block, target, points):
    metric = block["metric"]
    _audit_timing(row, target)
    if not _nonnegative(row["cost_proxy"]):
        raise ValueError("Invalid winning trial cost")
    prior = row["openml_fallback_score"]
    if not _score_value(prior, metric) or (metric == "roc_auc" and prior != 0.5):
        raise ValueError("Invalid score from the training-only constant predictor")
    if type(row["peak_memory_bytes"]) is not int or row["peak_memory_bytes"] <= 0:
        raise ValueError("Invalid process peak RSS")
    error = row["error"]
    if row["status"] == "failed":
        if row["score"] is not None or not error or error["phase"] not in ("fit", "prediction"):
            raise ValueError("Failed case retained a score or lacks a fit or prediction error")
        if error["phase"] == "fit":
            return
    elif row["status"] != "ok" or error is not None:
        raise ValueError("Invalid case outcome")

    trials, starts, cfo = (row[field] for field in ("trials", "portfolio_trials", "cfo_trials"))
    if (
        any(type(count) is not int or count < 0 for count in (trials, starts, cfo))
        or not block["min_trials"] <= trials <= block["max_trials"]
        or starts + cfo != trials
        or row["learner"] not in LEARNERS
        or not _hash(row["config_id"])
        or any(
            not _validation_score(row[field], metric) for field in ("validation_single", "validation_vote")
        )
        or row["strategy"] != "vote"
        or row.get("stack") is not None
        or row.get("fallback_reason") is not None
    ):
        raise ValueError("Invalid trial accounting, search winner or raw-vote metadata")
    if starts != len(points):
        raise ValueError("The first trial cycle differs from the prescribed warm starts")
    _audit_starts(row, points, prefix_size=len(points))
    if any(type(event["valid"]) is not bool for event in row["starts"]["events"]):
        raise ValueError("Invalid start validation outcome")

    trajectory, positions, members = (row[field] for field in ("trajectory", "positions", "members"))
    if (
        len(trajectory) != min(15, block["max_trials"])
        or type(row["candidates"]) is not int
        or not 1 <= row["candidates"] <= min(50, trials)
        or type(positions) is not int
        or any(type(trial) is not int or not 0 <= trial < trials for trial in trajectory)
        or any(
            member["learner"] not in LEARNERS
            or type(member["trial_id"]) is not int
            or type(member["count"]) is not int
            or not _hash(member["config_id"])
            or not _validation_score(member["score"], metric)
            for member in members
        )
    ):
        raise ValueError("Invalid Caruana candidate count, trajectory or member")
    _audit_member_weights(
        members, trajectory, positions, maximum=row["candidates"], distinct_configurations=False
    )
    if row["status"] == "ok":
        _audit_prediction(row, metric)


def _audit_block(block, cfg, configuration_id, artifacts, known, seen):
    panel, level, task, method = (block[field] for field in ("panel", "level", "task_id", "method"))
    name, metric = portfolio_run._tasks(panel)[task]
    budget = cfg["budgets"][panel][str(level)][str(task)]
    nominal = budget["seconds_per_fit"]
    digests = ("code_digest", "environment_digest", "portfolio_digest")
    if (
        (block["name"], block["metric"]) != (name, metric)
        or block["nominal_seconds"] != nominal
        or block["configuration_id"] != configuration_id
        or block["train_only"] is not False
        or any(block[field] != value for field, value in cfg["trial_limits"][panel].items())
        or any(block[field] != cfg[field] for field in digests)
        or [[row["fold"], row["seed"]] for row in block["rows"]] != cfg["cases"]
    ):
        raise ValueError(f"Invalid budget, identity or case schedule for {panel} {name} {level} {method}")
    points = artifacts[method].by_kind[KIND[metric]][:3] if method in artifacts else ()
    history = []
    for row in block["rows"]:
        label = f"{panel} {task} {level} {method} fold {row['fold']} seed {row['seed']}"
        try:
            if (
                row["record_sha256"] != portfolio_run.record_digest(row)
                or row["key"] != portfolio_run.case_key(row)
                or row["key"] in seen
                or any(
                    row[field] != block[field]
                    for field in portfolio_run.IDENTITY_FIELDS
                    if field not in ("fold", "seed")
                )
            ):
                raise ValueError("Corrupt, duplicate or misidentified case")
            partition = tuple(row[field] for field in PARTITION_FIELDS)
            if not all(map(_hash, partition[:2])) or any(
                type(n) is not int or n <= 0 for n in partition[2:4]
            ):
                raise ValueError("Invalid partition fingerprint or partition sizes")
            if known.get((task, row["fold"])) != partition:
                raise ValueError("Outer partition or training-only prior differs from the reference")
            _audit_case(row, block, timed.allowance(nominal, history), points)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{label}: {error}") from error
        history.append({"seconds": row["seconds"]})
        seen.add(row["key"])


def _smoke_partitions():
    partitions = {}
    for task, (_, metric) in portfolio_run.SMOKE_TASKS.items():
        _, target, splits, fingerprint = portfolio_run._load_task(task, Path(".cache/openml"))
        for fold, (train, test) in splits.items():
            partitions[task, fold] = (
                fingerprint,
                portfolio_run._split_fingerprint(fingerprint, fold, train, test),
                len(train),
                len(test),
                portfolio_run._constant_score(target[train], target[test], metric),
            )
    return partitions


def audit_run(raw):
    """Verify the complete schedule, official partitions and independent fit accounts."""
    cfg, jobs = _audit_config(raw)
    expected = {(portfolio_run._panel(task), task, method, level) for task, method, level in jobs}
    blocks = raw["blocks"]
    observed = {(row["panel"], row["task_id"], row["method"], row["level"]) for row in blocks}
    if len(blocks) != len(expected) or observed != expected:
        raise ValueError("Duplicate, missing or unexpected independent blocks")
    artifacts = {
        "v1": load_portfolio(ROOT / portfolio_run.PORTFOLIO_FILE),
        "cost": load_portfolio(ROOT / "benchmarks/portfolio/cost-v1.json"),
    }
    if cfg["portfolio_digests"] != {
        "cfo": None,
        **{name: artifact.sha256 for name, artifact in artifacts.items()},
    }:
        raise ValueError("Warm-start artifacts differ from their frozen identities")
    known = _smoke_partitions() if cfg["matrix"] == "smoke" else _reference_partitions()
    seen = set()
    for block in blocks:
        _audit_block(block, cfg, raw["configuration_id"], artifacts, known, seen)


def _paired_rows(raw):
    cases = {}
    failures = []
    fields = ("panel", "level", "task_id", "fold", "seed")
    for block in raw["blocks"]:
        method = block["method"]
        for record in block["rows"]:
            identity = {field: record[field] for field in fields}
            case = cases.setdefault(
                tuple(identity.values()),
                identity
                | {
                    field: block[field]
                    for field in ("metric", "name", "nominal_seconds", "min_trials", "max_trials")
                }
                | {field: record[field] for field in PARTITION_FIELDS[:-1]},
            )
            case[method] = record["score"]
            case.update({f"{method}_{field}": record.get(field) for field in ROW_FIELDS})
            case[f"{method}_members"] = len(record["members"]) if record["trials"] else None
            case[f"{method}_auto"] = record.get("auto_score") if record["status"] == "ok" else None
            case[f"{method}_native"] = record.get("shared_single_score") if record["status"] == "ok" else None
            case[f"{method}_error_phase"] = record["error"]["phase"] if record["error"] else None
            if record["error"]:
                failures.append(
                    identity | {"method": method, "name": block["name"], "error": record["error"]}
                )
    first = (*fields, "name", "metric", "nominal_seconds", "min_trials", "max_trials", *PARTITION_FIELDS[:-1])
    columns = [*first, *sorted(next(iter(cases.values())).keys() - set(first))] if cases else []
    paired = [{field: cases[key][field] for field in columns} for key in sorted(cases)]
    return paired, failures


def _compare(tasks, left, right, *, sensitivity, seed, draws):
    by_seed = defaultdict(list)
    observed = []
    complete = []
    incomplete = []
    expected_seeds = sorted({row["seed"] for rows in tasks.values() for row in rows})
    for task, rows in tasks.items():
        paired = [
            row
            for row in rows
            if all(_available(row, method, sensitivity) is not None for method in (left, right))
        ]
        observed.extend(paired)
        if len(paired) == len(rows):
            complete.append(_task_pair(paired, left, right, sensitivity))
        else:
            incomplete.append(task)
        for run_seed in expected_seeds:
            expected = sum(row["seed"] == run_seed for row in rows)
            actual = [row for row in paired if row["seed"] == run_seed]
            if expected and len(actual) == expected:
                by_seed[run_seed].append(_task_pair(actual, left, right, sensitivity))
    strata = [[row for row in complete if row["metric"] == metric] for metric in METRICS]
    return _impact_counts(complete) | {
        "tasks": len(complete),
        "expected_tasks": len(tasks),
        "incomplete_tasks": incomplete,
        "cases": {"expected": sum(map(len, tasks.values())), "observed": len(observed)},
        "observed_case_counts": _counts(
            _delta(row["metric"], _available(row, left, sensitivity), _available(row, right, sensitivity))[
                "raw_sign"
            ]
            for row in observed
        ),
        "by_metric": {
            metric: _metric_result(group, metric, seed=seed, draws=draws)
            for metric, group in zip(METRICS, strata)
        },
        "bootstrap_95": _bootstrap(strata, "practical_sign", seed=seed, draws=draws),
        "conservative_bootstrap_95": _bootstrap(strata, "conservative_sign", seed=seed, draws=draws),
        "by_seed": {
            str(run_seed): _impact_counts(by_seed[run_seed]) | {"tasks": len(by_seed[run_seed])}
            for run_seed in expected_seeds
        },
        "task_results": complete,
    }


def _timing(rows, left, right):
    count = len(rows)
    paired = [
        row for row in rows if all(_nonnegative(row.get(f"{method}_seconds")) for method in (left, right))
    ]
    seconds = {method: sum(row[f"{method}_seconds"] for row in paired) for method in (left, right)}
    candidate, reference = seconds[left], seconds[right]
    if len(paired) != count or not paired or min(candidate, reference) <= 0:
        spread = signed = None
    else:
        spread = max(candidate, reference) / min(candidate, reference) - 1
        signed = candidate / reference - 1
    return {
        "seconds": seconds,
        "cases": {"expected": count, "observed": len(paired)},
        "signed_ratio": signed,
        "spread": spread,
        "attempts_without_two_raw_scores": sum(
            row.get(left) is None or row.get(right) is None for row in paired
        ),
    }


def _meets(timing, threshold):
    spread = timing["spread"]
    return spread is not None and spread <= threshold + TOLERANCE


def _resource_ratios(tasks, left, right):
    ratios = defaultdict(dict)
    for task, rows in tasks.items():
        for field in RESOURCES:
            paired = [
                row[f"{left}_{field}"] / row[f"{right}_{field}"]
                for row in rows
                if row.get(left) is not None
                and row.get(right) is not None
                and row.get(f"{left}_{field}") is not None
                and (row.get(f"{right}_{field}") or 0) > 0
            ]
            ratios[field][str(task)] = _quantiles(paired) | {"pairs": len(paired)}
    return {
        field: _quantiles([value["median"] for value in by_task.values() if value["median"] is not None])
        | {
            "tasks": sum(value["median"] is not None for value in by_task.values()),
            "by_task": by_task,
        }
        for field, by_task in ratios.items()
    }


def _pair_analysis(tasks, left, right, *, seed, draws):
    by_task = {task: _timing(rows, left, right) for task, rows in tasks.items()}
    within_task = {task: rows for task, rows in tasks.items() if _meets(by_task[task], TASK_SPREAD)}
    pooled = _timing([row for rows in tasks.values() for row in rows], left, right)
    pooled_subset = _timing([row for rows in within_task.values() for row in rows], left, right)
    all_exact = _compare(tasks, left, right, sensitivity=False, seed=seed, draws=draws)
    subset_exact = _compare(within_task, left, right, sensitivity=False, seed=seed, draws=draws)
    return {
        "all_exact": all_exact,
        "within_task_time_limit": subset_exact,
        "failure_sensitivity": _compare(tasks, left, right, sensitivity=True, seed=seed, draws=draws),
        "within_task_time_limit_failure_sensitivity": _compare(
            within_task, left, right, sensitivity=True, seed=seed, draws=draws
        ),
        "timing": {
            "full": pooled
            | {
                "within_pool_limit": _meets(pooled, PANEL_SPREAD),
                "matched": len(within_task) == len(tasks)
                and _meets(pooled, PANEL_SPREAD)
                and all_exact["tasks"] == len(tasks),
            },
            "within_task_time_limit": pooled_subset
            | {
                "within_pool_limit": _meets(pooled_subset, PANEL_SPREAD),
                "matched": _meets(pooled_subset, PANEL_SPREAD) and subset_exact["tasks"] == len(within_task),
            },
            "tasks_within_limit": sorted(within_task),
            "by_task": {
                str(task): row | {"within_limit": task in within_task} for task, row in by_task.items()
            },
        },
        "resource_ratios": _resource_ratios(tasks, left, right),
    }


def _method_resources(rows, method):
    cases = [row for row in rows if row.get(method) is not None]
    return {
        "fit_cases": len(rows),
        "scored_cases": len(cases),
        "fit_failures": sum(row.get(f"{method}_error_phase") == "fit" for row in rows),
        "prediction_failures": sum(row.get(f"{method}_error_phase") == "prediction" for row in rows),
        "nominal_seconds": sum(row.get("nominal_seconds", 0) for row in rows),
        "timing": {field: sum(row.get(f"{method}_{field}") or 0 for row in rows) for field in ACCOUNTS},
        "fits_over_target": sum((row.get(f"{method}_overrun_seconds") or 0) > 0 for row in rows),
        "fits_over_nominal": sum(
            (row.get(f"{method}_seconds") or 0) > row.get("nominal_seconds", 0) for row in rows
        ),
        "search_over_nominal": sum(
            (row.get(f"{method}_search_seconds") or 0) > row.get("nominal_seconds", 0) for row in rows
        ),
        "trials": {
            field: _quantiles(
                [row[f"{method}_{field}"] for row in cases if row.get(f"{method}_{field}") is not None]
            )
            for field in TRIALS
        },
        "resources": {
            field: _quantiles(
                [row[f"{method}_{field}"] for row in cases if row.get(f"{method}_{field}") is not None]
            )
            for field in RESOURCES
        },
    }


def _task_resources(rows):
    first = rows[0]
    metrics = (*METHODS, *(f"{m}_{score}" for m in METHODS for score in ("auto", "native")))
    return {
        "task_id": first["task_id"],
        "name": first["name"],
        "metric": first["metric"],
        "nominal_seconds": first.get("nominal_seconds"),
        "cases": len(rows),
        "scores": {
            metric: _fold_mean(rows, metric, False)
            if all(row.get(metric) is not None for row in rows)
            else None
            for metric in metrics
        },
        "failure_sensitivity_scores": {
            method: _fold_mean(rows, method, True)
            if all(_available(row, method, True) is not None for row in rows)
            else None
            for method in METHODS
        },
        "by_method": {method: _method_resources(rows, method) for method in METHODS},
    }


def _mean_ranks(tasks, sensitivity):
    ranks = []
    for rows in tasks.values():
        if all(_available(row, method, sensitivity) is not None for row in rows for method in METHODS):
            scores = {method: _fold_mean(rows, method, sensitivity) for method in METHODS}
            ranks.append(_ranks(scores, _direction(rows[0]["metric"])))
    return {"tasks": len(ranks)} | {
        method: sum(row[method] for row in ranks) / len(ranks) if ranks else None for method in METHODS
    }


def _panel_fit_resources(tasks):
    per_task = [_task_resources(rows) for rows in tasks.values()]
    all_rows = [row for rows in tasks.values() for row in rows]
    by_method = {method: _method_resources(all_rows, method) for method in METHODS}
    for method in METHODS:
        for group, fields in (("trials", TRIALS), ("resources", RESOURCES)):
            for field in fields:
                medians = [task["by_method"][method][group][field]["median"] for task in per_task]
                by_method[method][group][field] = _quantiles(
                    [value for value in medians if value is not None]
                )
    return {"tasks": per_task, "by_method": by_method}


def summarize_pairs(rows, *, seed=701, draws=10000):
    """Use complete dataset blocks for inference and retain fit-level coverage."""
    if type(draws) is not int or draws < 1:
        raise ValueError("Expected a positive number of bootstrap draws")
    cells = defaultdict(lambda: defaultdict(list))
    cases = set()
    for row in rows:
        panel, level, task = row["panel"], str(row["level"]), row["task_id"]
        if (panel, level) not in CELL_ORDER:
            raise ValueError(f"Unknown panel and allowance {(panel, level)}")
        case = (panel, level, task, row["fold"], row["seed"])
        if case in cases:
            raise ValueError(f"Duplicate paired case {case}")
        cases.add(case)
        cells[panel, level][task].append(row)
    panels = defaultdict(dict)
    for panel, level in CELL_ORDER:
        if (panel, level) not in cells:
            continue
        tasks = dict(sorted(cells[panel, level].items()))
        panels[panel][level] = {
            "comparisons": {
                f"{left}_vs_{right}": _pair_analysis(tasks, left, right, seed=seed, draws=draws)
                for left, right in COMPARISONS
            },
            "resources": _panel_fit_resources(tasks),
            "mean_ranks": {
                "observed": _mean_ranks(tasks, False),
                "failure_sensitivity": _mean_ranks(tasks, True),
            },
        }
    return {"seed": seed, "draws": draws, "panels": dict(panels)}


def _panel_label(panel, level):
    if (panel, level) == PRIMARY:
        return "Later tasks at 2× (primary)"
    if panel == "later":
        return f"Later tasks at {level}×"
    return {"original": "Original tasks at the original allowances", "synthetic": "Synthetic smoke"}[panel]


def _pair_label(left, right):
    return f"{LABELS[left]} vs {LABELS[right]}"


def _comparison_rows(cell):
    for left, right in COMPARISONS:
        pair = cell["comparisons"][f"{left}_vs_{right}"]
        for field, label in (
            ("all_exact", "All exact pairs"),
            ("within_task_time_limit", "Within 5% on each task"),
        ):
            record = pair[field]
            timing = pair["timing"]["full" if field == "all_exact" else "within_task_time_limit"]
            yield (
                _pair_label(left, right),
                label,
                f"{record['tasks']}/{record['expected_tasks']}",
                f"{record['cases']['observed']}/{record['cases']['expected']}",
                _wtl(record["raw"]),
                _wtl(record["practical"]),
                _wtl(record["conservative"]),
                _interval(record["bootstrap_95"]),
                _pct(timing["signed_ratio"]),
                _pct(timing["spread"]),
                "Yes" if timing["matched"] else "No",
            )


def _method_timing_rows(cell):
    for method, resources in cell["resources"]["by_method"].items():
        times = resources["timing"]
        yield (
            LABELS[method],
            f"{resources['scored_cases']}/{resources['fit_cases']}",
            f"{resources['fit_failures']}/{resources['prediction_failures']}",
            *(_num(times[field], 2) for field in ACCOUNTS[:-1]),
            resources["fits_over_target"],
            resources["fits_over_nominal"],
            resources["search_over_nominal"],
            _num(times["overrun_seconds"], 2),
        )


def _panel_report(panel, level, cell):
    lines = [f"## {_panel_label(panel, level)}", ""]
    if panel == "synthetic":
        lines.extend(["Synthetic runs exercise the pipeline on one split and seed per problem type.", ""])
    lines.extend(
        _table(
            (
                "Comparison",
                "Scope",
                "Tasks",
                "Fit pairs",
                "Raw W/T/L",
                "Practical W/T/L",
                "Larger margin W/T/L",
                "Net practical wins 95% CI",
                "Signed fit ratio",
                "Pooled spread",
                "Matched",
            ),
            _comparison_rows(cell),
        )
    )
    pair_rows = []
    fallback_rows = []
    metric_rows = []
    seed_rows = []
    for left, right in COMPARISONS:
        label = _pair_label(left, right)
        pair = cell["comparisons"][f"{left}_vs_{right}"]
        timing = pair["timing"]
        ratios = pair["resource_ratios"]
        pair_rows.append(
            (
                label,
                len(timing["tasks_within_limit"]),
                len(timing["by_task"]),
                *(
                    f"{_num(ratios[field]['median'], 3)} / {_num(ratios[field]['p90'], 3)}"
                    for field in ("members", "model_bytes", "predict_seconds", "warm_predict_seconds")
                ),
            )
        )
        for score_key, scope in (
            ("failure_sensitivity", "All tasks"),
            ("within_task_time_limit_failure_sensitivity", "Within 5% on each task"),
        ):
            scores = pair[score_key]
            fallback_rows.append(
                (
                    label,
                    scope,
                    f"{scores['tasks']}/{scores['expected_tasks']}",
                    _wtl(scores["raw"]),
                    _wtl(scores["practical"]),
                    _wtl(scores["conservative"]),
                    _interval(scores["bootstrap_95"]),
                )
            )
        for score_key, scope in (
            ("all_exact", "All exact pairs"),
            ("within_task_time_limit", "Within 5% on each task"),
            ("failure_sensitivity", "With failure substitution"),
            ("within_task_time_limit_failure_sensitivity", "Within 5% with failure substitution"),
        ):
            scores = pair[score_key]
            for run_seed, values in scores["by_seed"].items():
                seed_rows.append(
                    (
                        label,
                        scope,
                        run_seed,
                        values["tasks"],
                        _wtl(values["raw"]),
                        _wtl(values["practical"]),
                        _wtl(values["conservative"]),
                    )
                )
            if score_key.endswith("failure_sensitivity"):
                continue
            for metric, values in scores["by_metric"].items():
                change = (
                    _num(values["median_change"], 5) if metric == "roc_auc" else _pct(values["median_change"])
                )
                metric_rows.append(
                    (
                        label,
                        scope,
                        metric,
                        values["tasks"],
                        change,
                        values["zero_references"],
                        _wtl(values["practical"]),
                        _interval(values["bootstrap_95"]),
                    )
                )
    lines.extend(["### Score changes by metric", ""])
    lines.extend(
        _table(
            (
                "Comparison",
                "Scope",
                "Metric",
                "Tasks",
                "Median improvement",
                "Zero loss references",
                "Practical W/T/L",
                "Net practical wins 95% CI",
            ),
            metric_rows,
        )
    )
    lines.extend(["### Fit time and search", ""])
    lines.extend(
        _table(
            (
                "Arm",
                "Scored fits",
                "Fit/prediction failures",
                "Fit s",
                "Targets s",
                "Search s",
                "Post-search s",
                "Selection s",
                "Native refit s",
                "Extra refits s",
                "Over target",
                "Over nominal",
                "Search over nominal",
                "Overrun s",
            ),
            _method_timing_rows(cell),
        )
    )
    lines.extend(
        _table(
            (
                "Arm",
                "Completed trials",
                "Warm-start trials",
                "CFO trials",
                "Candidates",
                "Active members",
                "Model bytes",
                "Process peak RSS bytes",
                "First prediction s",
                "Repeated prediction s",
            ),
            (
                (
                    LABELS[method],
                    *(_num(values["trials"][field]["median"], 1) for field in TRIALS),
                    *(
                        _num(values["resources"][field]["median"], 6 if field.endswith("seconds") else 1)
                        for field in RESOURCES
                    ),
                )
                for method, values in cell["resources"]["by_method"].items()
            ),
        )
    )
    lines.extend(
        _table(
            (
                "Comparison",
                "Tasks within 5%",
                "Tasks in panel",
                "Active member ratio",
                "Model byte ratio",
                "First prediction ratio",
                "Repeated prediction ratio",
            ),
            pair_rows,
        )
    )
    lines.extend(["### Score sensitivity", ""])
    lines.extend(
        _table(
            (
                "Comparison",
                "Failure substitution scope",
                "Tasks",
                "Raw W/T/L",
                "Practical W/T/L",
                "Larger margin W/T/L",
                "Net practical wins 95% CI",
            ),
            fallback_rows,
        )
    )
    lines.extend(
        _table(
            ("Comparison", "Scope", "Seed", "Tasks", "Raw W/T/L", "Practical W/T/L", "Larger margin W/T/L"),
            seed_rows,
        )
    )
    lines.extend(
        _table(
            ("Mean rank scope", "Tasks", *(LABELS[m] for m in METHODS)),
            (
                (scope.replace("_", " "), record["tasks"], *(_num(record[m], 2) for m in METHODS))
                for scope, record in cell["mean_ranks"].items()
            ),
        )
    )
    return lines


def _task_change(scores, metric, left, right):
    if scores[left] is None or scores[right] is None:
        return "—"
    change = _delta(metric, scores[left], scores[right])
    if metric == "roc_auc":
        return _num(change["auc_difference"], 5)
    if change["relative_loss_reduction"] is None:
        return f"{_num(change['absolute_loss_reduction'], 6)} absolute"
    return _pct(change["relative_loss_reduction"])


def _task_report(summary):
    lines = [
        "# Cost-constrained warm starts by task",
        "",
        (
            "Scores average seeds within each official fold and give folds equal weight. A positive change favors the first arm. "
            "AUC changes are absolute and loss changes are relative to the second arm unless its loss is zero. "
            "Fit times include all attempts. Positive signed time ratios mean the first arm took longer."
        ),
        "",
    ]
    for panel, level in CELL_ORDER:
        cell = summary["panels"].get(panel, {}).get(level)
        if cell is None:
            continue
        tasks = cell["resources"]["tasks"]
        lines.extend([f"## {_panel_label(panel, level)}", "", "### Raw votes", ""])
        lines.extend(
            _table(
                (
                    "Task",
                    "OpenML ID",
                    "Metric",
                    *(LABELS[m] for m in METHODS),
                    *(_pair_label(*pair) for pair in COMPARISONS),
                ),
                (
                    (
                        task["name"],
                        task["task_id"],
                        task["metric"],
                        *(_num(task["scores"][m], 6) for m in METHODS),
                        *(
                            _task_change(task["scores"], task["metric"], left, right)
                            for left, right in COMPARISONS
                        ),
                    )
                    for task in tasks
                ),
            )
        )
        lines.extend(["### Total charged fit time", ""])
        timing_rows = []
        for task in tasks:
            task_id = str(task["task_id"])
            timings = [
                cell["comparisons"][f"{left}_vs_{right}"]["timing"]["by_task"][task_id]
                for left, right in COMPARISONS
            ]
            timing_rows.append(
                (
                    task["name"],
                    _num(task["nominal_seconds"], 3),
                    *(_num(task["by_method"][m]["timing"]["seconds"], 2) for m in METHODS),
                    *(
                        f"{_pct(entry['signed_ratio'])} / {'Yes' if entry['within_limit'] else 'No'}"
                        for entry in timings
                    ),
                )
            )
        lines.extend(
            _table(
                (
                    "Task",
                    "Nominal s/fit",
                    *(f"{LABELS[m]} s" for m in METHODS),
                    *(f"{_pair_label(*pair)} ratio / ≤5%" for pair in COMPARISONS),
                ),
                timing_rows,
            )
        )
        lines.extend(["### Outcomes and resources by arm", ""])
        resource_rows = []
        for task in tasks:
            for method in METHODS:
                record = task["by_method"][method]
                resource_rows.append(
                    (
                        task["name"],
                        LABELS[method],
                        f"{record['scored_cases']}/{record['fit_cases']}",
                        _num(task["failure_sensitivity_scores"][method], 6),
                        _num(task["scores"][f"{method}_auto"], 6),
                        _num(task["scores"][f"{method}_native"], 6),
                        _num(record["timing"]["search_seconds"], 2),
                        _num(record["timing"]["selection_seconds"], 2),
                        _num(record["timing"]["native_refit_seconds"], 2),
                        _num(record["timing"]["extra_refit_seconds"], 2),
                        record["fits_over_target"],
                        _num(record["timing"]["overrun_seconds"], 2),
                        _num(record["trials"]["trials"]["median"], 1),
                        _num(record["trials"]["cfo_trials"]["median"], 1),
                        _num(record["resources"]["members"]["median"], 1),
                        _num(record["resources"]["model_bytes"]["median"], 1),
                        _num(record["resources"]["warm_predict_seconds"]["median"], 6),
                    )
                )
        lines.extend(
            _table(
                (
                    "Task",
                    "Arm",
                    "Scored fits",
                    "Failure sensitivity",
                    "Automatic gate",
                    "Native winner",
                    "Search s",
                    "Selection s",
                    "Native refit s",
                    "Extra refits s",
                    "Over target",
                    "Overrun s",
                    "Trials",
                    "CFO trials",
                    "Active members",
                    "Model bytes",
                    "Repeated prediction s",
                ),
                resource_rows,
            )
        )
    return "\n".join(lines)


def render(summary):
    lines = [
        "# Cost-constrained warm starts with Caruana voting",
        "",
        (
            f"The audit verified {summary['fit_records']:,} independent fits in {summary['paired_cases']:,} paired cases, "
            f"including {len(summary['failures']):,} fit or prediction failures."
        ),
        "",
        (
            "All arms use the original raw Azure-style Caruana vote. CFO uses FLAML’s own starting points. "
            "Current starts with the v1 prefix and Cost-constrained with the development-optimized prefix. "
            "The report treats the results as explanatory because the evaluation tasks were used in earlier experiments. "
            "[All dataset scores, timings and diagnostics](TASKS.md)"
        ),
        "",
        (
            "W/T/L lists wins, ties and losses for the first arm. The analysis averages seeds within each fold, "
            "folds within tasks, and weights tasks equally. Practical margins are 0.001 AUC and 1% relative loss. "
            "The larger margins are 0.005 AUC and 5% relative loss. The raw tie tolerance is 1e-10. "
            f"The {summary['draws']:,}-draw bootstrap resamples full tasks within metric and panel and estimates the "
            "proportion of practical wins minus losses. Failure sensitivity substitutes the training class priors "
            "or training target mean."
        ),
        "",
        (
            "The common nominal allowance covers the search, selection and full-data refits. The signed ratio is "
            "the first arm’s cumulative fit time divided by the second’s, minus one. Spread is the longer time divided "
            "by the shorter, minus one. A matched comparison has complete scores, at most 5% spread on every included task "
            "and at most 2% spread across those tasks. The tables include attempted fit time for failures. "
            "An overrun sums positive deviations from the adjusted targets. The resource tables summarize per-task medians, "
            "and the resource ratios show the median and 90th percentile across those tasks."
        ),
        "",
    ]
    for panel, level in CELL_ORDER:
        cell = summary["panels"].get(panel, {}).get(level)
        if cell is not None:
            lines.extend(_panel_report(panel, level, cell))
    lines.extend(
        [
            "## Reproduction",
            "",
            f"[Raw fits]({summary['raw_file']}) · [Paired cases](paired.csv) · [Numeric summary](summary.json)",
            "",
            f"Summary SHA-256 `{summary['sha256']}`",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=MAIN_OUTPUT / "runs.json.gz")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    path, output = args.input, args.output or args.input.parent
    try:
        open_input = gzip.open if path.suffix == ".gz" else Path.open
        with open_input(path, "rt", encoding="utf-8") as handle:
            raw = json.load(handle)
        audit_run(raw)
    except (EOFError, OSError, KeyError, TypeError, ValueError) as error:
        _write_json(output / "audit_errors.json", {"error": str(error), "source": str(path)})
        raise ValueError(f"Benchmark audit failed: {error}") from error
    paired, failures = _paired_rows(raw)
    summary = summarize_pairs(paired)
    output.mkdir(parents=True, exist_ok=True)
    raw_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    summary.update(
        matrix=raw["configuration"]["matrix"],
        configuration_id=raw["configuration_id"],
        raw_file=relpath(path.resolve(), output.resolve()),
        raw_sha256=raw_sha256,
        paired_sha256=_write_pairs(output / "paired.csv", paired),
        fit_records=sum(len(block["rows"]) for block in raw["blocks"]),
        paired_cases=len(paired),
        failures=failures,
    )
    summary["sha256"] = _digest(summary)
    _write_json(output / "summary.json", summary)
    (output / "REPORT.md").write_text(render(summary), encoding="utf-8")
    (output / "TASKS.md").write_text(_task_report(summary), encoding="utf-8")
    (output / "audit_errors.json").unlink(missing_ok=True)
    print(f"Audited {summary['fit_records']} fits. Summary SHA-256 {summary['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
