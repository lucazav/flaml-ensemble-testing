"""Audit and report matched-time tree portfolio benchmark results."""

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from math import isclose, isfinite
from os.path import relpath
from pathlib import Path
from statistics import mean, median

import numpy as np

from benchmarks import portfolio_run as runner
from benchmarks import timed
from benchmarks.run import _digest, _write_json
from benchmarks.summary import TOLERANCE, _direction, _ranks
from flaml_portfolio.portfolio import LEARNERS, load_portfolio

METHODS = runner.METHODS
COMPARISONS = (
    ("hybrid", "vote"),
    ("hybrid", "single"),
    ("hybrid", "stack"),
    ("vote", "single"),
    ("vote", "stack"),
    ("stack", "single"),
    ("hybrid", "auto"),
    ("hybrid", "hybrid_single"),
)
METRICS = ("roc_auc", "log_loss", "rmse")
LABELS = {
    "single": "FLAML single",
    "stack": "Stack",
    "vote": "Azure vote",
    "hybrid": "Hybrid",
    "auto": "Caruana automatic gate",
    "hybrid_single": "Hybrid’s single winner",
}
TASK_SPREAD = 0.05
PANEL_SPREAD = 0.02
PRIMARY = ("later", "2")
ROOT = Path(__file__).resolve().parents[1]


def _sign(delta, tolerance):
    return int(delta > tolerance) - int(delta < -tolerance)


def _counts(signs):
    frequencies = Counter(signs)
    return {"wins": frequencies[1], "ties": frequencies[0], "losses": frequencies[-1]}


def _margin_sign(delta, margin):
    return _sign(delta, margin + 1e-14)


def _delta(metric, candidate, reference):
    raw = _direction(metric) * (candidate - reference)
    if metric == "roc_auc":
        return {
            "auc_difference": raw,
            "raw_sign": _sign(raw, TOLERANCE),
            "practical_sign": _margin_sign(raw, 0.001),
            "conservative_sign": _margin_sign(raw, 0.005),
        }
    relative = raw / reference if reference else None
    if not reference:
        sign = -int(candidate > 0)
        signs = sign, sign, sign
    else:
        signs = _sign(raw, TOLERANCE), _margin_sign(relative, 0.01), _margin_sign(relative, 0.05)
    return dict(zip(("raw_sign", "practical_sign", "conservative_sign"), signs)) | {
        "relative_loss_reduction": relative,
        "absolute_loss_reduction": raw,
    }


def _available(row, method, sensitivity):
    value = row.get(method)
    if value is None and sensitivity:
        value = row.get(f"{method}_openml_fallback_score")
    return value


def _fold_mean(rows, method, sensitivity):
    by_fold = defaultdict(list)
    for row in rows:
        by_fold[row["fold"]].append(_available(row, method, sensitivity))
    return mean(mean(values) for values in by_fold.values())


def _task_pair(rows, left, right, sensitivity):
    candidate = _fold_mean(rows, left, sensitivity)
    reference = _fold_mean(rows, right, sensitivity)
    return {
        "task_id": rows[0]["task_id"],
        "name": rows[0]["name"],
        "metric": rows[0]["metric"],
        "candidate": candidate,
        "reference": reference,
        "comparison": _delta(rows[0]["metric"], candidate, reference),
    }


def _bootstrap(strata, field, *, seed, draws):
    count = sum(map(len, strata))
    if not count:
        return None
    rng = np.random.default_rng(seed)
    differences = np.zeros(draws)
    for group in strata:
        values = np.asarray([row["comparison"][field] for row in group], dtype=int)
        if values.size:
            samples = rng.integers(values.size, size=(draws, values.size))
            differences += values[samples].sum(axis=1)
    return np.percentile(differences / count, [2.5, 97.5]).tolist()


def _impact_counts(task_results):
    return {
        field: _counts(row["comparison"][f"{field}_sign"] for row in task_results)
        for field in ("raw", "practical", "conservative")
    }


def _metric_result(task_results, metric, *, seed, draws):
    field = "auc_difference" if metric == "roc_auc" else "relative_loss_reduction"
    changes = [row["comparison"][field] for row in task_results if row["comparison"][field] is not None]
    return _impact_counts(task_results) | {
        "tasks": len(task_results),
        "median_change": median(changes) if changes else None,
        "zero_references": len(task_results) - len(changes),
        "bootstrap_95": _bootstrap([task_results], "practical_sign", seed=seed, draws=draws),
        "conservative_bootstrap_95": _bootstrap([task_results], "conservative_sign", seed=seed, draws=draws),
    }


def _comparisons(tasks, *, sensitivity, seed, draws):
    summaries = {}
    for left, right in COMPARISONS:
        paired = []
        complete = []
        by_seed = defaultdict(list)
        for rows in tasks.values():
            valid = [
                row
                for row in rows
                if _available(row, left, sensitivity) is not None
                and _available(row, right, sensitivity) is not None
            ]
            paired.extend(valid)
            if len(valid) == len(rows):
                complete.append(_task_pair(rows, left, right, sensitivity))
            for run_seed in sorted({row["seed"] for row in rows}):
                expected = [row for row in rows if row["seed"] == run_seed]
                used = [row for row in valid if row["seed"] == run_seed]
                if len(expected) == len(used):
                    by_seed[str(run_seed)].append(_task_pair(used, left, right, sensitivity))
        strata = [[row for row in complete if row["metric"] == metric] for metric in METRICS]
        key = f"{left}_vs_{right}"
        summaries[key] = _impact_counts(complete) | {
            "tasks": len(complete),
            "cases": {"expected": sum(map(len, tasks.values())), "observed": len(paired)},
            "observed_case_counts": _counts(
                _delta(
                    row["metric"], _available(row, left, sensitivity), _available(row, right, sensitivity)
                )["raw_sign"]
                for row in paired
            ),
            "by_metric": {
                metric: _metric_result(group, metric, seed=seed, draws=draws)
                for metric, group in zip(METRICS, strata)
            },
            "bootstrap_95": _bootstrap(strata, "practical_sign", seed=seed, draws=draws),
            "conservative_bootstrap_95": _bootstrap(strata, "conservative_sign", seed=seed, draws=draws),
            "by_seed": {
                run_seed: _impact_counts(per_seed) | {"tasks": len(per_seed)}
                for run_seed, per_seed in by_seed.items()
            },
            "task_results": complete,
        }
    return summaries


def _mean_ranks(tasks, sensitivity):
    all_ranks = []
    for rows in tasks.values():
        if any(_available(row, method, sensitivity) is None for method in METHODS for row in rows):
            continue
        scores = {method: _fold_mean(rows, method, sensitivity) for method in METHODS}
        all_ranks.append(_ranks(scores, _direction(rows[0]["metric"])))
    return {
        "tasks": len(all_ranks),
        **{method: mean(row[method] for row in all_ranks) if all_ranks else None for method in METHODS},
    }


def _quantiles(values):
    return (
        {"median": median(values), "p90": float(np.percentile(values, 90))}
        if values
        else {
            "median": None,
            "p90": None,
        }
    )


def _sum_field(rows, method, field):
    values = [row.get(f"{method}_{field}") for row in rows]
    return (
        sum(value for value in values if value is not None)
        if any(value is not None for value in values)
        else None
    )


def _spread(seconds):
    if any(value is None or value <= 0 for value in seconds.values()):
        return None
    return max(seconds.values()) / min(seconds.values()) - 1


def _task_diagnostics(rows):
    """Keep the original allowance separate from time-account corrections."""
    minimum = rows[0].get("min_trials")
    successful = [row for row in rows if row["hybrid_status"] == "ok"]

    def aggregate(method, field, statistic):
        key = f"{method}_{field}"
        values = [row[key] for row in rows if row[f"{method}_status"] == "ok" and row.get(key) is not None]
        return statistic(values) if values else None

    return {
        "metric": rows[0]["metric"],
        "scores": {
            method: _fold_mean(rows, method, False)
            if all(row[f"{method}_status"] == "ok" for row in rows)
            else None
            for method in METHODS
        },
        "nominal_seconds": rows[0].get("nominal_seconds"),
        "min_trials": minimum,
        "hybrid_successes": len(successful),
        "hybrid_at_minimum": sum(row.get("hybrid_trials") == minimum for row in successful)
        if minimum is not None
        else None,
        "hybrid_search_over_nominal": sum(
            row["hybrid_search_seconds"] > row["nominal_seconds"]
            for row in successful
            if "hybrid_search_seconds" in row
        ),
        "hybrid_trials": aggregate("hybrid", "trials", median),
        "vote_trials": aggregate("vote", "trials", median),
        "hybrid_mean_search": aggregate("hybrid", "search_seconds", mean),
        "hybrid_mean_post": aggregate("hybrid", "post_seconds", mean),
        "vote_mean_fit": aggregate("vote", "seconds", mean),
    }


def _resources(tasks):
    per_task = []
    all_rows = []
    for rows in tasks.values():
        all_rows.extend(rows)
        seconds = {method: _sum_field(rows, method, "seconds") for method in METHODS}
        spread = _spread(seconds)
        pair_spread = _spread({method: seconds[method] for method in ("hybrid", "vote")})
        ratios = {}
        for control in METHODS[:-1]:
            ratios[control] = {}
            for field in ("predict_seconds", "warm_predict_seconds"):
                ratios[control][field] = _quantiles(
                    [
                        row[f"hybrid_{field}"] / row[f"{control}_{field}"]
                        for row in rows
                        if row.get(f"hybrid_{field}") is not None and (row.get(f"{control}_{field}") or 0) > 0
                    ]
                )
        per_task.append(
            {
                "task_id": rows[0]["task_id"],
                "name": rows[0]["name"],
                "seconds": seconds,
                "spread": spread,
                "diagnostics": _task_diagnostics(rows),
                "hybrid_vote_spread": pair_spread,
                "ratios": ratios,
                "resources": {
                    method: {
                        field: _quantiles(
                            [
                                row[f"{method}_{field}"]
                                for row in rows
                                if row.get(f"{method}_{field}") is not None
                            ]
                        )
                        for field in (
                            "model_bytes",
                            "peak_memory_bytes",
                            "predict_seconds",
                            "warm_predict_seconds",
                        )
                    }
                    for method in METHODS
                },
            }
        )
    seconds = {method: _sum_field(all_rows, method, "seconds") for method in METHODS}
    return {
        "tasks": per_task,
        "seconds": seconds,
        "spread": _spread(seconds),
        "hybrid_vote_spread": _spread({method: seconds[method] for method in ("hybrid", "vote")}),
        "nominal_seconds_per_method": sum(row.get("nominal_seconds", 0) for row in all_rows),
        "summed_overrun_seconds": {
            method: _sum_field(all_rows, method, "overrun_seconds") for method in METHODS
        },
        "warm_latency_ratio": {
            control: _quantiles(
                [
                    item["ratios"][control]["warm_predict_seconds"]["median"]
                    for item in per_task
                    if item["ratios"][control]["warm_predict_seconds"]["median"] is not None
                ]
            )
            for control in METHODS[:-1]
        },
    }


def _task_matched(resources, field):
    return {
        row["task_id"]
        for row in resources["tasks"]
        if row[field] is not None and row[field] <= TASK_SPREAD + TOLERANCE
    }


def _matched_impact(comparisons, task_ids):
    return {
        key: _impact_counts([item for item in value["task_results"] if item["task_id"] in task_ids])
        for key, value in comparisons.items()
    }


def _primary_gate(cell):
    comparison = cell["comparisons"]["hybrid_vs_vote"]
    against_single = cell["comparisons"]["hybrid_vs_single"]
    resources = cell["resources"]
    pair_spread = resources["hybrid_vote_spread"]
    latency = resources["warm_latency_ratio"]["vote"]["median"]
    seeds_passed = [
        run_seed
        for run_seed, record in comparison["by_seed"].items()
        if record["tasks"] == 9 and record["practical"]["wins"] > record["practical"]["losses"]
    ]
    criteria = {
        "all_9_datasets_within_5_percent": len(_task_matched(resources, "hybrid_vote_spread")) == 9,
        "panel_within_2_percent": pair_spread is not None and pair_spread <= PANEL_SPREAD + TOLERANCE,
        "all_fits_observed": comparison["cases"] == {"expected": 270, "observed": 270},
        "more_practical_wins_than_losses_against_vote": comparison["practical"]["wins"]
        > comparison["practical"]["losses"],
        "more_practical_wins_than_losses_against_single": against_single["practical"]["wins"]
        > against_single["practical"]["losses"],
        "median_warm_latency_at_most_vote": latency is not None and latency <= 1,
        "positive_practical_result_at_two_seeds": len(seeds_passed) >= 2,
    }
    return {
        "proceed_to_confirmation": all(criteria.values()),
        "criteria": criteria,
        "seeds_passed": seeds_passed,
    }


def summarize_pairs(rows, *, seed=701, draws=10000):
    """Use complete dataset blocks for inference and retain fit-level coverage."""
    if not isinstance(draws, int) or draws < 1:
        raise ValueError("Expected a positive number of bootstrap draws")
    cells = defaultdict(lambda: defaultdict(list))
    cases = set()
    for row in rows:
        panel, level, task = row["panel"], str(row["level"]), row["task_id"]
        case = (panel, level, task, row["fold"], row["seed"])
        if case in cases:
            raise ValueError(f"Duplicate paired case {case}")
        cases.add(case)
        cells[panel, level][task].append(row)
    panels = defaultdict(dict)
    for (panel, level), tasks in cells.items():
        all_rows = [row for task in tasks.values() for row in task]
        resources = _resources(tasks)
        comparisons = _comparisons(tasks, sensitivity=False, seed=seed, draws=draws)
        four_matched = _task_matched(resources, "spread")
        pair_matched = _task_matched(resources, "hybrid_vote_spread")
        panels[panel][level] = {
            "comparisons": comparisons,
            "failure_sensitivity": _comparisons(tasks, sensitivity=True, seed=seed, draws=draws),
            "fit_status": {
                method: {
                    "ok": sum(row.get(f"{method}_status") == "ok" for row in all_rows),
                    "failed": sum(row.get(f"{method}_status") == "failed" for row in all_rows),
                    "fallbacks": sum(bool(row.get(f"{method}_fallback_reason")) for row in all_rows),
                }
                for method in METHODS
            },
            "mean_ranks": {"observed": _mean_ranks(tasks, False), "sensitivity": _mean_ranks(tasks, True)},
            "resources": resources,
            "four_method_timing_matched": {
                "tasks": sorted(four_matched),
                "comparisons": _matched_impact(comparisons, four_matched),
            },
            "hybrid_vote_timing_matched": {
                "tasks": sorted(pair_matched),
                **_matched_impact(comparisons, pair_matched)["hybrid_vs_vote"],
            },
        }
    primary = panels.get(PRIMARY[0], {}).get(PRIMARY[1])
    return {
        "seed": seed,
        "draws": draws,
        "panels": dict(panels),
        "primary_decision": _primary_gate(primary) if primary else None,
    }


def _nonnegative(value):
    return type(value) in (float, int) and isfinite(value) and value >= 0


def _hash(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")


def _score_value(value, metric):
    return _nonnegative(value) and (metric != "roc_auc" or value <= 1)


def _audit_timing(row, target):
    if not _nonnegative(row["target_seconds"]) or not isclose(
        row["target_seconds"], target, rel_tol=0, abs_tol=TOLERANCE
    ):
        raise ValueError("Charged allowance differs from the method’s timing history")
    phases = (
        "search_seconds",
        "post_seconds",
        "selection_seconds",
        "native_refit_seconds",
        "extra_refit_seconds",
    )
    if any(not _nonnegative(row[field]) for field in (*phases, "seconds", "overrun_seconds")):
        raise ValueError("Non-finite or negative fit time")
    if not isclose(row["seconds"], row["search_seconds"] + row["post_seconds"], rel_tol=0, abs_tol=TOLERANCE):
        raise ValueError("Search and post-processing time do not reconstruct the total")
    if sum(row[field] for field in phases[2:]) > row["post_seconds"] + TOLERANCE:
        raise ValueError("Post-processing phases exceed the measured time")
    if not isclose(row["overrun_seconds"], max(0.0, row["seconds"] - target), rel_tol=0, abs_tol=TOLERANCE):
        raise ValueError("Fit time overrun does not reconstruct")


def _audit_member_weights(members, trajectory, positions, *, maximum, distinct_configurations=True):
    if not 1 <= positions <= len(trajectory) or not 1 <= len(members) <= maximum:
        raise ValueError("Invalid selection length or number of members")
    counts = Counter(trajectory[:positions])
    identities = [member["trial_id"] for member in members]
    configs = {member["config_id"] for member in members}
    if len(set(identities)) != len(identities) or (distinct_configurations and len(configs) != len(members)):
        raise ValueError("Active ensemble members must be distinct")
    if set(identities) != set(counts) or any(
        member["count"] != counts[member["trial_id"]] for member in members
    ):
        raise ValueError("Member counts differ from the selected positions")
    for member in members:
        weight = member["weight"]
        if not _nonnegative(weight) or not isclose(
            weight, member["count"] / positions, rel_tol=0, abs_tol=1e-14
        ):
            raise ValueError("Member weight differs from its selected frequency")
    if not isclose(sum(member["weight"] for member in members), 1.0, rel_tol=0, abs_tol=1e-14):
        raise ValueError("Member weights do not sum to one")


def _audit_starts(row, points, *, prefix_size):
    starts = row["starts"]
    events = starts["events"]
    expected = points[:prefix_size]
    if (
        starts["planned"] != prefix_size
        or starts["dispatched"] != row["portfolio_trials"]
        or starts["dispatched"] != len(events)
        or starts["accepted"] != sum(event["valid"] is True for event in events)
        or starts["skipped"] != prefix_size - len(events)
        or starts["skipped_ids"] != [point.id for point in expected[len(events) :]]
    ):
        raise ValueError("Portfolio start counts or skipped suffix differ from the artifact")
    for index, (event, point) in enumerate(zip(events, expected)):
        if (
            event["trial_id"] != index
            or event["queue_position"] != index // len(LEARNERS)
            or event["learner"] != point.learner
            or event["requested_id"] != point.id
            or not _hash(event["dispatched_id"])
            or not _hash(event["effective_id"])
        ):
            raise ValueError(f"Portfolio start {index} differs from the artifact or request order")
    if starts["skipped"] and row["cfo_trials"]:
        raise ValueError("Adaptive trials ran before the portfolio prefix was exhausted")


def _audit_selection(row, metric, settings, max_trials):
    method = row["method"]
    strategy = row["strategy"]
    if method not in ("vote", "hybrid"):
        if row["members"] or row["trajectory"] or row["positions"] or row["starts"] is not None:
            raise ValueError("Unexpected greedy selection metadata for a FLAML control")
        if method == "stack":
            learners = row["stack"]["learners"]
            if len(set(learners)) != len(learners) or len(learners) < 2 or not set(learners) <= set(LEARNERS):
                raise ValueError("Invalid FLAML stack learners")
        return
    positions = min(settings["positions"], max_trials) if method == "vote" else settings["positions"]
    if (
        len(row["trajectory"]) != positions
        or not 1 <= row["positions"] <= positions
        or not 1 <= row["candidates"] <= min(settings["max_candidates"], row["trials"])
        or any(type(trial) is not int or not 0 <= trial < row["trials"] for trial in row["trajectory"])
    ):
        raise ValueError("Invalid ensemble trajectory or candidate count")
    for member in row["members"]:
        if (
            member["learner"] not in LEARNERS
            or type(member["trial_id"]) is not int
            or not 0 <= member["trial_id"] < row["trials"]
            or not _hash(member["config_id"])
            or not _score_value(member["score"], metric)
        ):
            raise ValueError("Invalid member identity or validation score")
    single, vote = row["validation_single"], row["validation_vote"]
    if not _score_value(vote, metric) or strategy not in ("single", "vote"):
        raise ValueError("Invalid ensemble strategy or validation score")
    improve = _direction(metric) * (vote - single) > 1e-15 + 1e-14 * abs(single)
    if method == "vote":
        # Control selection counts trial IDs, including separately searched trials with identical configurations.
        _audit_member_weights(
            row["members"], row["trajectory"], row["positions"], maximum=50, distinct_configurations=False
        )
        if (strategy == "vote") != improve:
            raise ValueError("Azure automatic gate differs from the validation comparison")
    elif strategy == "vote":
        _audit_member_weights(
            row["members"], row["trajectory"], row["positions"], maximum=settings["max_members"]
        )
        if not improve or row["fallback_reason"]:
            raise ValueError("Hybrid vote did not satisfy its validation gate")
    else:
        # The retained native winner can differ from the first greedy position
        # when row normalization changes the validation ordering.
        _audit_member_weights(row["members"], [member["trial_id"] for member in row["members"]], 1, maximum=1)
        if row["members"][0]["config_id"] != row["config_id"]:
            raise ValueError("Hybrid fallback is not the native search winner")
        reason = row["fallback_reason"]
        if not reason or (reason == "no_validation_gain") == improve:
            raise ValueError("Hybrid winner fallback differs from the validation comparison")


def _audit_case(row, block, target, settings, points):
    _audit_timing(row, target)
    method, metric = row["method"], block["metric"]
    if not isinstance(row["peak_memory_bytes"], int) or row["peak_memory_bytes"] <= 0:
        raise ValueError("Invalid process peak RSS")
    if not block["train_only"]:
        fallback = row["openml_fallback_score"]
        if not _score_value(fallback, metric) or (metric == "roc_auc" and fallback != 0.5):
            raise ValueError("Invalid score from training-only constant predictor")
    if row["status"] == "failed":
        if row["score"] is not None or not row["error"] or row["error"]["phase"] not in ("fit", "prediction"):
            raise ValueError("Failed case retained a score or lacks an error")
        if row["error"]["phase"] == "fit":
            return
    elif row["status"] != "ok" or row["error"] is not None:
        raise ValueError("Invalid case outcome")
    trials, starts, cfo = row["trials"], row["portfolio_trials"], row["cfo_trials"]
    if (
        any(type(n) is not int or n < 0 for n in (trials, starts, cfo))
        or not block["min_trials"] <= trials <= block["max_trials"]
        or starts + cfo != trials
        or (method != "hybrid" and starts)
        or row["learner"] not in LEARNERS
        or not _hash(row["config_id"])
        or not _score_value(row["validation_single"], metric)
    ):
        raise ValueError("Invalid effective trial count, learner or validation metric")
    if method == "hybrid":
        _audit_starts(row, points, prefix_size=settings["prefix_size"])
    _audit_selection(row, metric, settings, block["max_trials"])
    if block["train_only"] or row["status"] == "failed":
        return
    if (
        not _score_value(row["score"], metric)
        or not _nonnegative(row["predict_seconds"])
        or not _nonnegative(row["warm_predict_seconds"])
        or not isinstance(row["model_bytes"], int)
        or row["model_bytes"] <= 0
    ):
        raise ValueError("Missing or invalid prediction score, inference time or model size")
    if method in ("vote", "hybrid") and not _score_value(row["shared_single_score"], metric):
        raise ValueError("Missing shared-search single score")
    if method == "vote":
        expected = row["score"] if row["strategy"] == "vote" else row["shared_single_score"]
        if row["auto_score"] != expected:
            raise ValueError("Azure automatic score differs from its gated prediction")
    if method == "hybrid" and row["strategy"] == "single" and row["score"] != row["shared_single_score"]:
        raise ValueError("Hybrid fallback score differs from its single winner")


def _audit_configuration(raw):
    config = raw["configuration"]
    if (
        raw["schema_version"] != runner.SCHEMA_VERSION
        or raw["matrix"] != config["matrix"]
        or raw["configuration_id"] != _digest(config)
        or config["code_digest"] != _digest(config["source_sha256"])
        or config["environment_digest"] != _digest(config["environment"])
        or tuple(config["methods"]) != METHODS
    ):
        raise ValueError("Run configuration, code or environment digest differs")
    for name, digest in config["source_sha256"].items():
        path = (ROOT / name).resolve()
        if (
            not path.is_relative_to(ROOT)
            or not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            raise ValueError(f"Training source changed since the experiment: {name}")
    if raw["matrix"] == "main":
        artifact = load_portfolio(ROOT / runner.PORTFOLIO_FILE)
        if raw["stage"] not in ("primary", "complete"):
            raise ValueError("Unexpected main matrix stage")
        cells = (
            [("later", 2)]
            if raw["stage"] == "primary"
            else [("original", "original"), ("later", 1), ("later", 2), ("later", 4)]
        )
        cases = timed.CASES
    elif raw["matrix"] == "smoke" and raw["stage"] == "complete":
        artifact = runner._smoke_portfolio()
        if config["portfolio_digest"] != artifact.sha256:
            artifact = load_portfolio(ROOT / runner.PORTFOLIO_FILE)
        cells, cases = [("synthetic", "smoke")], timed.CASES[:1]
    else:
        raise ValueError("Unknown report matrix or stage")
    provenance = runner._verify_main_artifact(artifact) if raw["matrix"] == "main" else None
    if (
        config.get("offline_provenance") != provenance
        or config["portfolio_digest"] != artifact.sha256
        or config["portfolio_source_manifest_sha256"] != artifact.source_manifest_sha256
        or config["portfolio_grid_sha256"] != artifact.grid_sha256
        or config["portfolio_builder_revision"] != artifact.builder_revision
        or config["cases"] != [list(case) for case in cases]
    ):
        raise ValueError("Portfolio identity or prescribed case order differs")
    return config, artifact, cells, cases


def _audit_blocks(raw, blocks, config, artifact, cells, cases, *, train_only=False):
    keys = [(block["panel"], block["level"], block["task_id"], block["method"]) for block in blocks]
    methods = ("hybrid",) if train_only else METHODS
    expected = {
        (panel, level, task, method)
        for panel, level in cells
        for task in runner._budget_entries(panel, level)[0]
        for method in methods
    }
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Duplicate or missing independent method blocks")
    seen = set()
    partitions = {}
    for block in blocks:
        panel, level, task = (block[field] for field in ("panel", "level", "task_id"))
        name, metric = runner._tasks(panel)[task]
        entries, limits = runner._budget_entries(panel, level)
        if (
            block["name"] != name
            or block["metric"] != metric
            or block["configuration_id"] != raw["configuration_id"]
            or (block["min_trials"], block["max_trials"]) != limits
            or config["budgets"][panel][str(level)][str(task)] != entries[task]
            or block["nominal_seconds"] != entries[task]["seconds_per_fit"]
            or block["train_only"] != train_only
            or [(row["fold"], row["seed"]) for row in block["rows"]] != cases
        ):
            raise ValueError(
                f"Incorrect budget, identity or fold coverage for {panel} {name} {level} {block['method']}"
            )
        history = []
        kind = {"roc_auc": "binary", "log_loss": "multiclass", "rmse": "regression"}[metric]
        for row in block["rows"]:
            label = f"{panel} {task} {level} {block['method']} fold {row['fold']} seed {row['seed']}"
            try:
                if (
                    row["record_sha256"] != runner.record_digest(row)
                    or row["key"] != runner.case_key(row)
                    or row["key"] in seen
                    or any(
                        row[field] != block[field]
                        for field in runner.IDENTITY_FIELDS
                        if field not in ("fold", "seed")
                    )
                    or any(
                        row[field] != config[field]
                        for field in ("code_digest", "environment_digest", "portfolio_digest")
                    )
                ):
                    raise ValueError("Corrupt, duplicate or misidentified case")
                if not all(_hash(row[field]) for field in ("data_fingerprint", "split_fingerprint")) or any(
                    type(row[field]) is not int or row[field] <= 0 for field in ("train_rows", "test_rows")
                ):
                    raise ValueError("Invalid partition fingerprint or partition sizes")
                split = tuple(
                    row[field]
                    for field in (
                        "data_fingerprint",
                        "split_fingerprint",
                        "train_rows",
                        "test_rows",
                        "openml_fallback_score",
                    )
                )
                if partitions.setdefault((panel, task, row["fold"]), split) != split:
                    raise ValueError("Methods, levels or seeds use different outer partitions or priors")
                _audit_case(
                    row,
                    block,
                    timed.allowance(block["nominal_seconds"], history),
                    config["settings"],
                    artifact.by_kind[kind],
                )
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{label}: {error}") from error
            history.append({"seconds": row["seconds"]})
            seen.add(row["key"])


def audit_run(raw):
    """Reject corrupt results and verify the full prescribed set of fit records."""
    config, artifact, cells, cases = _audit_configuration(raw)
    _audit_blocks(raw, raw["blocks"], config, artifact, cells, cases)
    if raw["matrix"] == "smoke":
        pilots = [("later", "pilot")] if "later" in config["budgets"] else cells
        _audit_blocks(raw, raw["pilots"], config, artifact, pilots, [(0, 701)], train_only=True)


ROW_FIELDS = (
    "key",
    "record_sha256",
    "status",
    "openml_fallback_score",
    "learner",
    "config_id",
    "strategy",
    "fallback_reason",
    "validation_single",
    "validation_vote",
    "seconds",
    "target_seconds",
    "overrun_seconds",
    "search_seconds",
    "post_seconds",
    "native_refit_seconds",
    "selection_seconds",
    "extra_refit_seconds",
    "predict_seconds",
    "warm_predict_seconds",
    "model_bytes",
    "peak_memory_bytes",
    "trials",
    "portfolio_trials",
    "cfo_trials",
    "candidates",
    "positions",
)


def _paired_rows(raw):
    groups = defaultdict(dict)
    failures = []
    for block in raw["blocks"]:
        for row in block["rows"]:
            panel, level, task, fold, run_seed, method = (
                row[field] for field in ("panel", "level", "task_id", "fold", "seed", "method")
            )
            pair = (panel, level, task, fold, run_seed)
            if row["status"] == "failed":
                failures.append(
                    {
                        **{field: row[field] for field in runner.IDENTITY_FIELDS},
                        "key": row["key"],
                        "name": block["name"],
                        "error": row["error"],
                    }
                )
            groups[pair][method] = row | {
                "metric": block["metric"],
                "name": block["name"],
                "nominal_seconds": block["nominal_seconds"],
                "min_trials": block["min_trials"],
            }
    paired = []
    for pair, models in sorted(groups.items()):
        row = dict(zip(("panel", "level", "task_id", "fold", "seed"), pair))
        row.update(
            {
                field: models["hybrid"][field]
                for field in (
                    "name",
                    "metric",
                    "nominal_seconds",
                    "min_trials",
                    "data_fingerprint",
                    "split_fingerprint",
                    "train_rows",
                    "test_rows",
                )
            }
        )
        row["auto"] = models["vote"]["auto_score"] if models["vote"]["status"] == "ok" else None
        row["hybrid_single"] = (
            models["hybrid"]["shared_single_score"] if models["hybrid"]["status"] == "ok" else None
        )
        row["auto_openml_fallback_score"] = models["vote"]["openml_fallback_score"]
        row["hybrid_single_openml_fallback_score"] = models["hybrid"]["openml_fallback_score"]
        for method in METHODS:
            source = models[method]
            row[method] = source["score"]
            row.update({f"{method}_{field}": source[field] for field in ROW_FIELDS})
            row[f"{method}_members"] = len(source["members"])
            row[f"{method}_unique_configurations"] = len(
                {member["config_id"] for member in source["members"]}
            )
            row[f"{method}_stack_learners"] = " ".join((source["stack"] or {}).get("learners", ()))
            row[f"{method}_starts_skipped"] = source["starts"]["skipped"] if source["starts"] else 0
        hybrid = models["hybrid"]
        row["hybrid_vote_without_native"] = (
            hybrid["status"] == "ok"
            and hybrid["strategy"] == "vote"
            and hybrid["config_id"] not in {member["config_id"] for member in hybrid["members"]}
        )
        paired.append(row)
    return paired, failures


def _published_inspections(rows, primary):
    car = [row for row in rows if row["task_id"] == 359960]
    phishing = [row for row in rows if row["task_id"] == 359971 and str(row["level"]) == "2"]
    result = {}
    if car:
        by_fold = [row for row in car if row["fold"] in (2, 3) and row["seed"] == 42]
        result["car"] = {
            "published_cases": [
                {field: row[field] for field in ("fold", "seed", *METHODS)} for row in by_fold
            ],
            "largest_log_loss": {
                method: max((row[method] for row in car if row[method] is not None), default=None)
                for method in METHODS
            },
        }
    if phishing:
        comparison = primary["comparisons"]["hybrid_vs_vote"]
        result["phishing_websites"] = {
            "previously_audited_matching_rows": 7564,
            "previously_audited_total_rows": 11055,
            "comparison": next((row for row in comparison["task_results"] if row["task_id"] == 359971), None),
            "practical_counts_excluding_task": _counts(
                row["comparison"]["practical_sign"]
                for row in comparison["task_results"]
                if row["task_id"] != 359971
            ),
        }
    return result


def _selection_summary(rows):
    return {
        f"{panel}/{level}": {
            method: {
                "trials": _quantiles(
                    [row[f"{method}_trials"] for row in selected if row[f"{method}_status"] == "ok"]
                ),
                "unique_configurations": _quantiles(
                    [
                        row[f"{method}_unique_configurations"]
                        for row in selected
                        if row[f"{method}_status"] == "ok"
                    ]
                ),
                "fallback_reasons": dict(
                    sorted(
                        Counter(
                            row[f"{method}_fallback_reason"]
                            for row in selected
                            if row[f"{method}_fallback_reason"]
                        ).items()
                    )
                ),
                "skipped_starts": sum(row[f"{method}_starts_skipped"] for row in selected),
            }
            for method in METHODS
        }
        for (panel, level), selected in _group_cells(rows).items()
    }


def _group_cells(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["panel"], str(row["level"])].append(row)
    return groups


def _pct(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def _num(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def _wtl(counts):
    return "/".join(str(counts[key]) for key in ("wins", "ties", "losses"))


def _table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |" for row in rows),
        "",
    ]


def _interval(bounds):
    return "—" if bounds is None else " to ".join(map(_pct, bounds))


def _primary_report(primary, decision):
    gate_labels = {
        "all_9_datasets_within_5_percent": "All nine hybrid/vote dataset timing spreads are at most 5%",
        "panel_within_2_percent": "Hybrid/vote panel timing spread is at most 2%",
        "all_fits_observed": "All planned hybrid and Azure vote fits returned valid predictions",
        "more_practical_wins_than_losses_against_vote": "Hybrid has more practical wins than losses against Azure vote",
        "more_practical_wins_than_losses_against_single": "Hybrid has more practical wins than losses against FLAML single",
        "median_warm_latency_at_most_vote": "Hybrid median warm latency is at or below Azure vote",
        "positive_practical_result_at_two_seeds": "Hybrid has a positive practical result at two or more search seeds",
    }
    comparisons = primary["comparisons"]
    pair = comparisons["hybrid_vs_vote"]
    lines = ["## Primary comparison on the later panel at 2×", ""]
    outcome = (
        "The result meets the confirmation rule."
        if decision["proceed_to_confirmation"]
        else "The result falls short of the confirmation rule."
    )
    lines.extend(
        [
            f"Hybrid’s practical record against Azure vote was **{_wtl(pair['practical'])}** across {pair['tasks']} complete datasets. {outcome}",
            "",
            *_table(
                ("Prespecified condition", "Met"),
                ((label, "Yes" if decision["criteria"][key] else "No") for key, label in gate_labels.items()),
            ),
            *_table(
                ("Metric", "Tasks", "Median improvement", "Practical W/T/L", "95% bootstrap interval"),
                (
                    (
                        metric,
                        entry["tasks"],
                        _num(entry["median_change"]) if metric == "roc_auc" else _pct(entry["median_change"]),
                        _wtl(entry["practical"]),
                        _interval(entry["bootstrap_95"]),
                    )
                    for metric, entry in pair["by_metric"].items()
                ),
            ),
            *_table(
                ("Seed", "Datasets", "Versus Azure vote", "Versus FLAML single"),
                (
                    (
                        run_seed,
                        record["tasks"],
                        _wtl(record["practical"]),
                        _wtl(
                            comparisons["hybrid_vs_single"]["by_seed"].get(
                                run_seed, {"practical": _counts(())}
                            )["practical"]
                        ),
                    )
                    for run_seed, record in pair["by_seed"].items()
                ),
            ),
            *_table(
                ("Dataset", "Metric", "Hybrid", "Azure vote", "Improvement", "Hybrid/vote fit spread"),
                (
                    (
                        row["name"],
                        row["metric"],
                        _num(row["candidate"], 6),
                        _num(row["reference"], 6),
                        _num(row["comparison"]["auc_difference"], 6)
                        if row["metric"] == "roc_auc"
                        else (
                            _pct(row["comparison"]["relative_loss_reduction"])
                            if row["comparison"]["relative_loss_reduction"] is not None
                            else _num(row["comparison"]["absolute_loss_reduction"], 6) + " absolute"
                        ),
                        _pct(
                            next(
                                item["hybrid_vote_spread"]
                                for item in primary["resources"]["tasks"]
                                if item["task_id"] == row["task_id"]
                            )
                        ),
                    )
                    for row in pair["task_results"]
                ),
            ),
        ]
    )
    matched = primary["hybrid_vote_timing_matched"]
    resources = primary["resources"]
    warm = resources["warm_latency_ratio"]["vote"]["median"]
    lines.extend(
        [
            f"The hybrid and Azure vote timing comparison covered {len(matched['tasks'])} datasets within 5%. The practical record on that subset was {_wtl(matched['practical'])}.",
            "",
            (
                f"The overall hybrid/vote fit spread was **{_pct(resources['hybrid_vote_spread'])}**. "
                f"The median warm prediction time ratio was **{_num(warm, 3)}**. A ratio below one favors the hybrid."
            ),
            "",
            "### Where the hybrid spent its time",
            "",
            (
                "Each fit must finish at least nine trials before it can stop. Search includes preprocessing. "
                "Finalization includes selection, full-data refits and cleanup. Fit times are means in seconds "
                "over successful fits. Trial counts are medians. The last column compares search alone with "
                "the nominal allowance before the controller adjusts for earlier fits."
            ),
            "",
            *_time_table(resources["tasks"]),
        ]
    )
    return lines


def _time_table(tasks):
    rows = []
    for task in tasks:
        d = task["diagnostics"]
        rows.append(
            (
                task["name"],
                _num(d["nominal_seconds"], 2),
                f"{_num(d['hybrid_trials'], 1)} / {_num(d['vote_trials'], 1)}",
                f"{d['hybrid_at_minimum']}/{d['hybrid_successes']}",
                _num(d["hybrid_mean_search"], 3),
                _num(d["hybrid_mean_post"], 3),
                _num(d["vote_mean_fit"], 3),
                f"{d['hybrid_search_over_nominal']}/{d['hybrid_successes']}",
            )
        )
    return _table(
        (
            "Dataset",
            "Budget (s)",
            "Trials hybrid / vote",
            "Hybrid at minimum",
            "Hybrid search (s)",
            "Hybrid finalization (s)",
            "Vote fit (s)",
            "Hybrid search over budget",
        ),
        rows,
    )


def _task_report(summary):
    lines = [
        "# Tree portfolio results by dataset",
        "",
        "[Return to the study](REPORT.md) · [Paired cases](paired.csv)",
        "",
        (
            "Scores average seeds within each official fold, then average the folds. Higher ROC AUC is better. "
            "Lower log loss and RMSE are better. A missing score indicates an incomplete dataset block. "
            "Timing spread is the ratio of the longer to shorter total fit time minus one. "
            "The pair compares the hybrid with the local Azure-style vote."
        ),
        "",
        (
            "The timing tables show median trial counts and mean seconds per successful fit. "
            "The last column counts searches that exceeded the nominal budget before any final refit, "
            "independent of the timing corrections applied by the controller."
        ),
        "",
    ]
    for panel, levels in summary["panels"].items():
        for level, cell in levels.items():
            tasks = cell["resources"]["tasks"]
            title = f"{panel.title()} panel" + (f" at {level}×" if level.isdigit() else "")
            lines.extend(
                [
                    f"## {title}",
                    "",
                    *_table(
                        (
                            "Dataset",
                            "Metric",
                            *(LABELS[m] for m in METHODS),
                            "Pair spread",
                            "Four-method spread",
                        ),
                        (
                            (
                                t["name"],
                                t["diagnostics"]["metric"],
                                *(_num(t["diagnostics"]["scores"][m], 6) for m in METHODS),
                                _pct(t["hybrid_vote_spread"]),
                                _pct(t["spread"]),
                            )
                            for t in tasks
                        ),
                    ),
                    f"The minimum is {tasks[0]['diagnostics']['min_trials']} trials per fit.",
                    "",
                    *_time_table(tasks),
                ]
            )
    return "\n".join(lines)


def _panel_report(panel, level, cell):
    resources = cell["resources"]
    n = len(resources["tasks"])
    four_matched = cell["four_method_timing_matched"]
    pair_matched = cell["hybrid_vote_timing_matched"]
    rows = []
    for candidate, reference in COMPARISONS:
        key = f"{candidate}_vs_{reference}"
        item = cell["comparisons"][key]
        sensitivity = cell["failure_sensitivity"][key]
        rows.append(
            (
                f"{LABELS[candidate]} vs {LABELS[reference]}",
                f"{item['cases']['observed']}/{item['cases']['expected']}",
                item["tasks"],
                _wtl(item["raw"]),
                _wtl(item["practical"]),
                _wtl(item["conservative"]),
                _interval(item["bootstrap_95"]),
                _wtl(four_matched["comparisons"][key]["practical"]),
                _wtl(sensitivity["practical"]),
            )
        )
    return [
        f"### {panel.title()} panel, {level + '×' if level.isdigit() else level} allowance",
        "",
        f"{len(four_matched['tasks'])} of {n} datasets met the four-method 5% timing threshold. The overall spread was {_pct(resources['spread'])}.",
        "",
        (
            f"For hybrid versus Azure vote alone, the overall fit-time spread was "
            f"{_pct(resources['hybrid_vote_spread'])}. Within the {len(pair_matched['tasks'])} "
            f"datasets meeting the pairwise 5% threshold, the hybrid recorded "
            f"**{_wtl(pair_matched['practical'])}** practical wins/ties/losses. "
            "The timing-matched column below uses the four-method threshold."
        ),
        "",
        *_table(
            (
                "Comparison",
                "Observed fit pairs",
                "Complete datasets",
                "Raw W/T/L",
                "Practical W/T/L",
                "Larger margins W/T/L",
                "95% bootstrap interval",
                "Timing-matched W/T/L",
                "Failure sensitivity W/T/L",
            ),
            rows,
        ),
        *_table(
            (
                "Method",
                "Fit seconds",
                "Overrun seconds",
                "Valid fits",
                "Failed fits",
                "Fallbacks",
                "Mean rank",
            ),
            (
                (
                    LABELS[method],
                    _num(resources["seconds"][method], 2),
                    _num(resources["summed_overrun_seconds"][method], 2),
                    cell["fit_status"][method]["ok"],
                    cell["fit_status"][method]["failed"],
                    cell["fit_status"][method]["fallbacks"],
                    _num(cell["mean_ranks"]["observed"][method], 2),
                )
                for method in METHODS
            ),
        ),
    ]


def _resource_report(primary):
    resources = primary["resources"]
    return [
        "## Primary inference and model resources",
        "",
        (
            "Ratios use the same test batch within each fold and seed. The latency gate takes each dataset’s "
            "median warm ratio and then the median across datasets. First prediction follows serialization for "
            "the model size measurement. Peak RSS is the worker’s absolute memory use during fit, including "
            "memory it already held."
        ),
        "",
        *_table(
            (
                "Dataset",
                "Hybrid/vote first batch median / p90",
                "Hybrid/vote warm batch median / p90",
                "Model KiB median, hybrid / vote",
                "Fit peak MiB p90, hybrid / vote",
            ),
            (
                (
                    entry["name"],
                    *(
                        " / ".join(
                            _num(entry["ratios"]["vote"][field][stat], 2) for stat in ("median", "p90")
                        )
                        for field in ("predict_seconds", "warm_predict_seconds")
                    ),
                    *(
                        " / ".join(
                            _num(value / units if value is not None else None, 1)
                            for value in (
                                entry["resources"][method][field][stat] for method in ("hybrid", "vote")
                            )
                        )
                        for field, stat, units in (
                            ("model_bytes", "median", 1024),
                            ("peak_memory_bytes", "p90", 1024**2),
                        )
                    ),
                )
                for entry in resources["tasks"]
            ),
        ),
    ]


def render(summary, *, output=ROOT / runner.MAIN_OUTPUT):
    """Render the audited, reproducible numeric summary for readers."""
    panel_data = summary["panels"]
    primary = panel_data.get(PRIMARY[0], {}).get(PRIMARY[1])
    lines = [
        "# Matched-time FLAML tree portfolios",
        "",
        f"The audit verified {summary['fit_records']:,} fit records, including {len(summary['failures']):,} failed fits.",
        "",
        (
            "Each method received the same nominal time allowance. The minimum trial count "
            "and full-data refits can force overruns. Use the timing-matched subsets when "
            "comparing methods with different measured training costs. The overrun totals "
            "sum only positive deviations from the adjusted targets."
        ),
        "",
        (
            "Azure vote denotes the local Azure-style Caruana implementation on FLAML trials. "
            "All four methods ran locally. W/T/L means wins, ties and losses for the first method in each comparison. "
            "See [all dataset scores and fit times](TASKS.md)."
        ),
        "",
    ]
    if primary:
        lines.extend(_primary_report(primary, summary["primary_decision"]))
    lines.extend(
        [
            "## Results by panel and allowance",
            "",
            (
                "The report averages seeds within each fold and then gives each fold equal weight. Dataset comparisons and ranks use complete dataset blocks. "
                "The fit-pair denominator shows how many cases were observed. On failures, the sensitivity analysis substitutes a prediction from training class priors or the training target mean."
            ),
            "",
            (
                "Practical margins are 0.001 AUC and 1% relative loss. The larger margins are 0.005 AUC and 5% relative loss. "
                "When the reference loss is zero, a positive loss counts as a deterioration and the report gives the absolute loss change. "
                f"The {summary['draws']:,}-draw bootstrap resamples whole datasets within metric and panel. Its interval estimates the proportion of practical wins minus losses."
            ),
            "",
        ]
    )
    for panel, cell_levels in panel_data.items():
        for level, cell in cell_levels.items():
            lines.extend(_panel_report(panel, level, cell))
    if primary:
        lines.extend(_resource_report(primary))
    count = summary["hybrid_votes_without_native"]
    lines.extend(
        [
            (
                f"Across these panels, {count} fitted hybrid votes omitted the native search winner. The selector "
                "normalizes probability rows before scoring standalone candidates. Tiny changes can break exact "
                "ties in ROC AUC, so the first greedy selection can differ from FLAML’s winner."
            ),
            "",
        ]
    )
    inspections = summary["inspections"]
    results = relpath(ROOT / "results", Path(output).resolve())
    if inspections:
        lines.extend(["## Published stress cases", ""])
    if "car" in inspections:
        car = inspections["car"]
        lines.extend(
            [
                f"The previously replayed Car cases were folds 2 and 3 at seed 42. The table shows log loss on those same cases under this timing protocol. [Published replay]({results}/multiseed/REPORT.md)",
                "",
                *_table(
                    ("Case", *(LABELS[m] for m in METHODS)),
                    (
                        (f"Fold {row['fold']}", *(_num(row[m], 6) for m in METHODS))
                        for row in car["published_cases"]
                    ),
                ),
                "The maximum observed Car log loss was "
                + ", ".join(
                    f"{_num(car['largest_log_loss'][method], 6)} for {LABELS[method]}" for method in METHODS
                )
                + ".",
                "",
            ]
        )
    if "phishing_websites" in inspections:
        phishing = inspections["phishing_websites"]
        change = phishing["comparison"]
        auc = (
            f" Hybrid’s AUC difference against Azure vote was {_num(change['comparison']['auc_difference'], 6)}."
            if change
            else ""
        )
        lines.extend(
            [
                (
                    f"The official PhishingWebsites folds have {phishing['previously_audited_matching_rows']:,} of "
                    f"{phishing['previously_audited_total_rows']:,} test rows with matching predictor vectors in training.{auc} "
                    f"The sensitivity excluding this task gives a practical record of {_wtl(phishing['practical_counts_excluding_task'])} against Azure vote. [Input audit]({results}/validation/data_checks.csv)"
                ),
                "",
            ]
        )
    lines.extend(
        [
            "## Reproduction",
            "",
            (
                "The raw fit records include trial, validation, timing and prediction metadata. The per-case table contains one row per paired fold and seed. "
                "The numeric summary contains the resource measurements for every dataset, larger-margin intervals, per-seed results and failure details. "
                f"[Raw fits]({summary['raw_file']}) · [Paired cases](paired.csv) · [Numeric summary](summary.json)"
            ),
            "",
            f"Summary SHA-256 `{summary['sha256']}`",
            "",
        ]
    )
    return "\n".join(lines)


def _write_pairs(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", choices=("main", "smoke"), default="main")
    parser.add_argument("--stage", choices=("all", "primary"), default="all")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    default_folder = runner.MAIN_OUTPUT if args.matrix == "main" else runner.SMOKE_OUTPUT
    basename = "primary-runs.json" if args.stage == "primary" else "runs.json"
    path = args.input or default_folder / basename
    output = args.output or (path.parent / "primary" if args.stage == "primary" else path.parent)
    raw = runner._read_record(path)
    stage = "primary" if args.stage == "primary" else "complete"
    if raw is None or raw.get("matrix") != args.matrix or raw.get("stage") != stage:
        parser.error(f"Expected a {stage} {args.matrix} result at {path}")
    try:
        audit_run(raw)
    except (ValueError, KeyError, TypeError) as error:
        _write_json(output / "audit_errors.json", {"error": str(error), "source": str(path)})
        raise ValueError(f"Benchmark audit failed: {error}") from error
    paired, failures = _paired_rows(raw)
    summary = summarize_pairs(paired)
    output.mkdir(parents=True, exist_ok=True)
    paired_sha256 = _write_pairs(output / "paired.csv", paired)
    primary = summary["panels"].get(PRIMARY[0], {}).get(PRIMARY[1])
    summary.update(
        matrix=args.matrix,
        stage=stage,
        configuration_id=raw["configuration_id"],
        raw_file=relpath(path.resolve(), output.resolve()),
        raw_sha256=_digest(raw),
        paired_sha256=paired_sha256,
        fit_records=sum(len(block["rows"]) for block in raw["blocks"]),
        paired_cases=len(paired),
        failures=failures,
        inspections=_published_inspections(paired, primary),
        selection=_selection_summary(paired),
        hybrid_votes_without_native=sum(row["hybrid_vote_without_native"] for row in paired),
    )
    summary["sha256"] = _digest(summary)
    _write_json(output / "summary.json", summary)
    (output / "REPORT.md").write_text(render(summary, output=output), encoding="utf-8")
    (output / "TASKS.md").write_text(_task_report(summary), encoding="utf-8")
    print(f"Audited {summary['fit_records']} fits. Summary SHA-256 {summary['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
