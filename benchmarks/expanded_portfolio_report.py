"""Audit and report six versus three cost-constrained Caruana warm starts and CFO."""

import argparse
import gzip
import hashlib
from collections import defaultdict
from os.path import relpath
from pathlib import Path
from statistics import mean

from benchmarks import cost_portfolio_report as previous
from benchmarks import portfolio_run, timed
from benchmarks.portfolio_report import (
    _available,
    _fold_mean,
    _hash,
    _interval,
    _nonnegative,
    _num,
    _pct,
    _quantiles,
    _score_value,
    _table,
    _write_pairs,
    _wtl,
)
from benchmarks.run import _digest, _write_json
from benchmarks.summary import TOLERANCE, _direction, _ranks
from flaml_portfolio._search import matches_start
from flaml_portfolio.portfolio import LEARNERS, Point, _decode

MAIN_OUTPUT = Path("results/expanded_portfolio/main")
PREFIX = {"cfo": 0, "three": 3, "six": 6}
LABELS = {"cfo": "CFO", "three": "Three starts", "six": "Six starts"}
COMPARISONS = (("six", "three"), ("six", "cfo"), ("three", "cfo"))
DIAGNOSTICS = ("portfolio_seconds", "second_cycle_seconds", "accepted_starts")


def _audit_config(raw):
    from benchmarks import expanded_portfolio_run as runner

    cfg = raw["configuration"]
    environment = cfg["environment"]
    matrix, workers = cfg["matrix"], environment["workers"]
    if (
        matrix not in ("main", "smoke")
        or type(workers) is not int
        or workers not in range(1, 5)
        or raw["configuration_id"] != _digest(cfg)
        or cfg["environment_digest"] != _digest(environment)
        or raw.get("matrix", matrix) != matrix
        or raw.get("schema_version", runner.SCHEMA_VERSION) != runner.SCHEMA_VERSION
    ):
        raise ValueError("Invalid run matrix, worker count or configuration identity")
    expected = runner.configuration(workers, smoke=matrix == "smoke")
    if cfg.keys() != expected.keys() or any(
        cfg[field] != expected[field] for field in expected.keys() - {"environment", "environment_digest"}
    ):
        raise ValueError("Source, artifact, budget or case schedule differs from the frozen configuration")
    baseline = expected["environment"]
    if (
        environment.keys() != baseline.keys()
        or environment["thread_environment"] != baseline["thread_environment"]
        or environment["versions"].keys() != baseline["versions"].keys()
        or environment["versions"]["flaml"] != "3.1.0"
    ):
        raise ValueError("Invalid execution environment or thread limits")
    if cfg["methods"] != list(PREFIX) or any(
        limit["min_trials"] != 6 for limit in cfg["trial_limits"].values()
    ):
        raise ValueError("All three arms must run with a common six-trial minimum")
    return cfg, runner.jobs(cfg), runner._artifacts()


def _audit_case(row, block, target, points):
    previous._audit_case(row, block, target, points)
    if row["error"] and row["error"]["phase"] == "fit":
        if any(row[field] for field in ("trials", "portfolio_trials", "cfo_trials", "members", "starts")):
            raise ValueError("A failed fit retains completed search records")
        return

    events = row["starts"]["events"]
    for event, point in zip(events, points, strict=True):
        if (
            event["requested"] != point.config
            or any(
                Point.from_dict(event["learner"], event[field]).id != event[f"{field}_id"]
                for field in ("requested", "dispatched", "effective")
            )
            or not matches_start(event["requested"], event["dispatched"])
        ):
            raise ValueError("Portfolio start configurations differ from the artifact or event identities")
        if not _nonnegative(event["seconds"]):
            raise ValueError("Invalid portfolio trial time")
    if sum(event["seconds"] for event in events) > row["search_seconds"] + TOLERANCE:
        raise ValueError("Portfolio trial time exceeds the measured search")
    for member in row["members"]:
        index = member["trial_id"]
        if index < len(events):
            event = events[index]
            if not event["valid"] or (member["learner"], member["config_id"]) != (
                event["learner"],
                event["effective_id"],
            ):
                raise ValueError("Active portfolio member differs from the effective trial")
    if row["status"] == "ok" and (
        not all(_score_value(row[field], block["metric"]) for field in ("auto_score", "shared_single_score"))
        or not _nonnegative(row["shared_single_predict_seconds"])
    ):
        raise ValueError("Missing or invalid diagnostic score or inference time")


def _audit_block(block, cfg, configuration_id, artifacts, known, seen):
    panel, level, task, method = (block[field] for field in ("panel", "level", "task_id", "method"))
    name, metric = portfolio_run._tasks(panel)[task]
    nominal = cfg["budgets"][panel][str(level)][str(task)]["seconds_per_fit"]
    if (
        (block["name"], block["metric"]) != (name, metric)
        or block["nominal_seconds"] != nominal
        or block["configuration_id"] != configuration_id
        or block["train_only"] is not False
        or any(block[field] != value for field, value in cfg["trial_limits"][panel].items())
        or any(
            block[field] != cfg[field] for field in ("code_digest", "environment_digest", "portfolio_digest")
        )
        or [[row["fold"], row["seed"]] for row in block["rows"]] != cfg["cases"]
    ):
        raise ValueError(f"Invalid budget, identity or case schedule for {panel} {name} {level} {method}")
    artifact = artifacts[method]
    points = artifact.by_kind[previous.KIND[metric]][: PREFIX[method]] if artifact else ()
    if len(points) != PREFIX[method] or tuple(point.learner for point in points) != LEARNERS * (
        len(points) // 3
    ):
        raise ValueError(f"Invalid artifact prefix for {method} {metric}")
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
            partition = tuple(row[field] for field in previous.PARTITION_FIELDS)
            if not all(map(_hash, partition[:2])) or any(
                type(n) is not int or n <= 0 for n in partition[2:4]
            ):
                raise ValueError("Invalid partition fingerprints or sizes")
            if known.get((task, row["fold"])) != partition:
                raise ValueError("Outer partition or training-only prior differs from the reference")
            _audit_case(row, block, timed.allowance(nominal, history), points)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{label}: {error}") from error
        history.append({"seconds": row["seconds"]})
        seen.add(row["key"])


def audit_run(raw):
    """Verify official partitions, independent fit accounts and both starting queues."""
    cfg, jobs, artifacts = _audit_config(raw)
    expected = {(portfolio_run._panel(task), task, method, level) for task, method, level in jobs}
    blocks = raw["blocks"]
    observed = {(row["panel"], row["task_id"], row["method"], row["level"]) for row in blocks}
    if len(blocks) != len(expected) or observed != expected:
        raise ValueError("Duplicate, missing or unexpected independent blocks")
    if cfg["portfolio_digests"] != {
        method: artifact.sha256 if artifact else None for method, artifact in artifacts.items()
    }:
        raise ValueError("Warm-start artifacts differ from their frozen identities")
    known = previous._smoke_partitions() if cfg["matrix"] == "smoke" else previous._reference_partitions()
    seen = set()
    for block in blocks:
        _audit_block(block, cfg, raw["configuration_id"], artifacts, known, seen)


def _paired_rows(raw):
    paired, failures = previous._paired_rows(raw)
    diagnostics = {}
    fields = ("panel", "level", "task_id", "fold", "seed")
    for block in raw["blocks"]:
        method = block["method"]
        for row in block["rows"]:
            values = diagnostics.setdefault(tuple(row[field] for field in fields), {})
            starts = row["starts"]
            if starts is None:
                times, accepted = None, None
            else:
                times = [event["seconds"] for event in starts["events"]]
                accepted = starts["accepted"]
            members = row["members"] if row["status"] == "ok" else []
            by_learner = {
                learner: {member["config_id"] for member in members if member["learner"] == learner}
                for learner in LEARNERS
            }
            chosen_starts = {
                member["trial_id"]: member["config_id"]
                for member in members
                if member["trial_id"] < (len(times) if times is not None else 0)
            }
            values.update(
                {
                    f"{method}_portfolio_seconds": sum(times) if times is not None else None,
                    f"{method}_second_cycle_seconds": sum(times[3:]) if times and len(times) > 3 else None,
                    f"{method}_accepted_starts": accepted,
                    f"{method}_vote_uses_second_cycle": any(index >= 3 for index in chosen_starts),
                    f"{method}_vote_same_family_distinct": any(len(ids) > 1 for ids in by_learner.values()),
                    f"{method}_vote_both_starts": any(
                        i in chosen_starts
                        and i + 3 in chosen_starts
                        and chosen_starts[i] != chosen_starts[i + 3]
                        for i in range(3)
                    ),
                }
            )
    for pair in paired:
        values = diagnostics[tuple(pair[field] for field in fields)]
        pair.update(sorted(values.items()))
    return paired, failures


def _method_resources(rows, method):
    summary = previous._method_resources(rows, method)
    completed = [row for row in rows if row.get(f"{method}_trials")]
    summary.update(
        completed_searches=len(completed),
        fits_at_minimum=sum(row[f"{method}_trials"] == row["min_trials"] for row in completed),
        fits_at_maximum=sum(row[f"{method}_trials"] == row["max_trials"] for row in completed),
        portfolio_seconds=sum(row.get(f"{method}_portfolio_seconds") or 0 for row in completed),
        second_cycle_seconds=sum(row.get(f"{method}_second_cycle_seconds") or 0 for row in completed),
        votes_using_second_cycle=sum(bool(row.get(f"{method}_vote_uses_second_cycle")) for row in rows),
        votes_with_same_family_distinct=sum(
            bool(row.get(f"{method}_vote_same_family_distinct")) for row in rows
        ),
        votes_using_both_starts=sum(bool(row.get(f"{method}_vote_both_starts")) for row in rows),
        start_diagnostics={
            field: _quantiles(
                [row[f"{method}_{field}"] for row in completed if row.get(f"{method}_{field}") is not None]
            )
            for field in DIAGNOSTICS
        },
    )
    return summary


def _scores(rows, methods, *, sensitivity=False):
    return {
        method: _fold_mean(rows, method, sensitivity)
        if all(_available(row, method, sensitivity) is not None for row in rows)
        else None
        for method in methods
    }


def _panel_resources(tasks):
    scores = (*PREFIX, *(f"{m}_{score}" for m in PREFIX for score in ("auto", "native")))
    per_task = []
    for task, rows in tasks.items():
        per_task.append(
            {
                "task_id": task,
                **{field: rows[0][field] for field in ("name", "metric", "nominal_seconds")},
                "cases": len(rows),
                "scores": _scores(rows, scores),
                "failure_sensitivity_scores": _scores(rows, PREFIX, sensitivity=True),
                "by_method": {method: _method_resources(rows, method) for method in PREFIX},
            }
        )
    all_rows = [row for rows in tasks.values() for row in rows]
    by_method = {method: _method_resources(all_rows, method) for method in PREFIX}
    for method, summary in by_method.items():
        for group, fields in (
            ("trials", previous.TRIALS),
            ("resources", previous.RESOURCES),
            ("start_diagnostics", DIAGNOSTICS),
        ):
            for field in fields:
                medians = [task["by_method"][method][group][field]["median"] for task in per_task]
                summary[group][field] = _quantiles([value for value in medians if value is not None])
    return {"tasks": per_task, "by_method": by_method}


def _mean_ranks(resources, score_key):
    ranks = [
        _ranks({method: task[score_key][method] for method in PREFIX}, _direction(task["metric"]))
        for task in resources["tasks"]
        if all(task[score_key][method] is not None for method in PREFIX)
    ]
    return {"tasks": len(ranks)} | {
        method: mean(row[method] for row in ranks) if ranks else None for method in PREFIX
    }


def summarize_pairs(rows, *, seed=701, draws=10000):
    """Reuse the task-block bootstrap and pairwise timing checks from the preceding study."""
    if type(draws) is not int or draws < 1:
        raise ValueError("Expected a positive number of bootstrap draws")
    cells = defaultdict(lambda: defaultdict(list))
    cases = set()
    for row in rows:
        panel, level, task = row["panel"], str(row["level"]), row["task_id"]
        if (panel, level) not in previous.CELL_ORDER:
            raise ValueError(f"Unknown panel and allowance {(panel, level)}")
        case = (panel, level, task, row["fold"], row["seed"])
        if case in cases:
            raise ValueError(f"Duplicate paired case {case}")
        cases.add(case)
        cells[panel, level][task].append(row)

    panels = defaultdict(dict)
    for panel, level in previous.CELL_ORDER:
        if (panel, level) not in cells:
            continue
        tasks = dict(sorted(cells[panel, level].items()))
        resources = _panel_resources(tasks)
        panels[panel][level] = {
            "comparisons": {
                f"{left}_vs_{right}": previous._pair_analysis(tasks, left, right, seed=seed, draws=draws)
                for left, right in COMPARISONS
            },
            "resources": resources,
            "mean_ranks": {
                "observed": _mean_ranks(resources, "scores"),
                "failure_sensitivity": _mean_ranks(resources, "failure_sensitivity_scores"),
            },
        }
    return {
        "seed": seed,
        "draws": draws,
        "primary": {"panel": "later", "level": 2, "comparison": "six_vs_three"},
        "panels": dict(panels),
    }


def _cells(summary):
    for panel, level in previous.CELL_ORDER:
        cell = summary["panels"].get(panel, {}).get(level)
        if cell is not None:
            yield previous._panel_label(panel, level), cell


def _comparisons(cell):
    for left, right in COMPARISONS:
        yield f"{LABELS[left]} vs {LABELS[right]}", cell["comparisons"][f"{left}_vs_{right}"]


def _score_rows(cell):
    for label, pair in _comparisons(cell):
        for key, timing_key, scope in (
            ("all_exact", "full", "All exact pairs"),
            ("within_task_time_limit", "within_task_time_limit", "Within 5% on each task"),
        ):
            scores, timing = pair[key], pair["timing"][timing_key]
            yield (
                label,
                scope,
                f"{scores['tasks']}/{scores['expected_tasks']}",
                f"{scores['cases']['observed']}/{scores['cases']['expected']}",
                *(_wtl(scores[margin]) for margin in ("raw", "practical", "conservative")),
                _interval(scores["bootstrap_95"]),
                _pct(timing["signed_ratio"]),
                _pct(timing["spread"]),
                "Yes" if timing["matched"] else "No",
            )


def _metric_rows(cell):
    for label, pair in _comparisons(cell):
        for key, scope in (("all_exact", "All exact pairs"), ("within_task_time_limit", "Within 5%")):
            for metric, scores in pair[key]["by_metric"].items():
                change = (
                    _num(scores["median_change"], 5) if metric == "roc_auc" else _pct(scores["median_change"])
                )
                yield (
                    label,
                    scope,
                    metric,
                    scores["tasks"],
                    change,
                    scores["zero_references"],
                    _wtl(scores["practical"]),
                    _interval(scores["bootstrap_95"]),
                )


def _sensitivity_rows(cell):
    for label, pair in _comparisons(cell):
        for key, scope in (
            ("failure_sensitivity", "All tasks"),
            ("within_task_time_limit_failure_sensitivity", "Within 5% on each task"),
        ):
            scores = pair[key]
            yield (
                label,
                scope,
                f"{scores['tasks']}/{scores['expected_tasks']}",
                *(_wtl(scores[margin]) for margin in ("raw", "practical", "conservative")),
                _interval(scores["bootstrap_95"]),
            )


def _resource_rows(cell):
    for method, resources in cell["resources"]["by_method"].items():
        timing = resources["timing"]
        yield (
            LABELS[method],
            f"{resources['scored_cases']}/{resources['fit_cases']}",
            f"{resources['fit_failures']}/{resources['prediction_failures']}",
            *(_num(timing[field], 2) for field in previous.ACCOUNTS),
            resources["fits_over_target"],
            resources["fits_over_nominal"],
            resources["search_over_nominal"],
        )


def _trial_rows(cell):
    for method, resources in cell["resources"]["by_method"].items():
        yield (
            LABELS[method],
            f"{resources['fits_at_minimum']}/{resources['completed_searches']}",
            resources["fits_at_maximum"],
            *(_num(resources["trials"][field]["median"], 1) for field in previous.TRIALS),
            _num(resources["portfolio_seconds"], 2),
            _num(resources["second_cycle_seconds"], 2),
            *(
                _num(resources["resources"][field]["median"], 6 if field.endswith("seconds") else 1)
                for field in previous.RESOURCES
            ),
        )


def _panel_report(title, cell):
    lines = [f"## {title}", ""]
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
            _score_rows(cell),
        )
    )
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
            _metric_rows(cell),
        )
    )
    lines.extend(["### Fit time and resources", ""])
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
                "Overrun s",
                "Over target",
                "Over nominal",
                "Search over nominal",
            ),
            _resource_rows(cell),
        )
    )
    lines.extend(
        _table(
            (
                "Arm",
                "At six trials",
                "At trial cap",
                "Trials",
                "Warm-start trials",
                "CFO trials",
                "Candidates",
                "Warm-start trial s",
                "Second-cycle trial s",
                "Active members",
                "Model bytes",
                "Process peak RSS bytes",
                "First prediction s",
                "Repeated prediction s",
            ),
            _trial_rows(cell),
        )
    )
    lines.extend(
        _table(
            (
                "Arm",
                "Votes scored",
                "Votes using a second-cycle point",
                "Votes using both starts of a family",
                "Votes with distinct configurations from one family",
            ),
            (
                (
                    LABELS[method],
                    row["scored_cases"],
                    row["votes_using_second_cycle"],
                    row["votes_using_both_starts"],
                    row["votes_with_same_family_distinct"],
                )
                for method, row in cell["resources"]["by_method"].items()
            ),
        )
    )
    lines.extend(
        _table(
            (
                "Comparison",
                "Member ratio",
                "Model byte ratio",
                "Peak RSS ratio",
                "First prediction ratio",
                "Repeated prediction ratio",
            ),
            (
                (
                    label,
                    *(
                        f"{_num(ratio['median'], 3)} / {_num(ratio['p90'], 3)}"
                        for ratio in (pair["resource_ratios"][field] for field in previous.RESOURCES)
                    ),
                )
                for label, pair in _comparisons(cell)
            ),
        )
    )
    lines.extend(["### Failure sensitivity", ""])
    lines.extend(
        _table(
            (
                "Comparison",
                "Scope",
                "Tasks",
                "Raw W/T/L",
                "Practical W/T/L",
                "Larger margin W/T/L",
                "Net practical wins 95% CI",
            ),
            _sensitivity_rows(cell),
        )
    )
    lines.extend(
        _table(
            ("Mean rank scope", "Tasks", *LABELS.values()),
            (
                (scope.replace("_", " "), record["tasks"], *(_num(record[m], 2) for m in PREFIX))
                for scope, record in cell["mean_ranks"].items()
            ),
        )
    )
    return lines


def render(summary):
    lines = [
        "# Six versus three cost-constrained Caruana warm starts",
        "",
        (
            f"The audit verified {summary['fit_records']:,} independent fits in {summary['paired_cases']:,} paired "
            f"cases, including {len(summary['failures']):,} fit or prediction failures."
        ),
        "",
        (
            "All arms use the original raw Azure-style Caruana vote, FLAML's CFO search, and a common six-trial "
            "minimum. The three-start arm uses the first cycle from `cost-v1`. The six-start arm uses that same "
            "cycle followed by the development-selected cycle from `cost-six`. CFO uses FLAML's own starting "
            "points. The primary comparison is six versus three starts on the later tasks at 2×. The study is "
            "explanatory because these tasks were used in earlier experiments."
        ),
        "",
        (
            "W/T/L lists wins, ties and losses for the first arm. The analysis averages seeds within folds and "
            "folds within tasks, then weights tasks equally. Practical margins are 0.001 AUC and 1% relative loss. "
            "The larger margins are 0.005 AUC and 5% relative loss. The raw tie tolerance is 1e-10. "
            f"The {summary['draws']:,}-draw bootstrap with seed {summary['seed']} resamples tasks within metric "
            "and panel and estimates the net practical win proportion. Failure sensitivity substitutes the training "
            "class priors or target mean. The numeric summary includes per-seed results and larger-margin intervals."
        ),
        "",
        (
            "Fit time charges search, selection and full-data refits, including time spent on failed attempts. "
            "The signed fit ratio is the first arm's cumulative fit time divided by the second's, minus one. "
            "Spread is the longer time divided by the shorter, minus one. A time match requires complete scores, "
            "at most 5% spread on every included task and at most 2% spread across those tasks. Warm-start trial "
            "times are cumulative FLAML trial durations within the search. Trial and resource medians aggregate "
            "per-task medians. Resource ratios report the median and 90th percentile across tasks."
        ),
        "",
    ]
    for title, cell in _cells(summary):
        lines.extend(_panel_report(title, cell))
    lines.extend(
        [
            "## Reproduction",
            "",
            (
                f"[Raw fits]({summary['raw_file']}) · [Paired cases](paired.csv) · "
                "[Numeric summary](summary.json) · [Task scores and timings](TASKS.md)"
            ),
            "",
            f"Summary SHA-256 `{summary['sha256']}`",
            "",
        ]
    )
    return "\n".join(lines)


def _task_report(summary):
    lines = [
        "# Six versus three warm starts by task",
        "",
        (
            "Scores average seeds within folds and give folds equal weight. Positive changes favor the first arm. "
            "AUC changes are absolute. Loss changes are relative to the second arm unless its loss is zero. "
            "Fit seconds include all attempted fits."
        ),
        "",
    ]
    pair_labels = [f"{LABELS[left]} vs {LABELS[right]}" for left, right in COMPARISONS]
    for title, cell in _cells(summary):
        tasks = cell["resources"]["tasks"]
        lines.extend([f"## {title}", "", "### Raw votes", ""])
        lines.extend(
            _table(
                ("Task", "OpenML ID", "Metric", *LABELS.values(), *pair_labels),
                (
                    (
                        task["name"],
                        task["task_id"],
                        task["metric"],
                        *(_num(task["scores"][m], 6) for m in PREFIX),
                        *(
                            previous._task_change(task["scores"], task["metric"], left, right)
                            for left, right in COMPARISONS
                        ),
                    )
                    for task in tasks
                ),
            )
        )
        lines.extend(["### Fit time and search", ""])
        lines.extend(
            _table(
                (
                    "Task",
                    "Nominal s/fit",
                    *(f"{label} s" for label in LABELS.values()),
                    *(f"{label} spread" for label in pair_labels),
                ),
                (
                    (
                        task["name"],
                        _num(task["nominal_seconds"], 3),
                        *(_num(task["by_method"][m]["timing"]["seconds"], 2) for m in PREFIX),
                        *(
                            _pct(pair["timing"]["by_task"][str(task["task_id"])]["spread"])
                            for _, pair in _comparisons(cell)
                        ),
                    )
                    for task in tasks
                ),
            )
        )
        lines.extend(
            _table(
                (
                    "Task",
                    "Arm",
                    "Scored fits",
                    "At six trials",
                    "Over target",
                    "Overrun s",
                    "Search s",
                    "Warm-start trial s",
                    "Second-cycle trial s",
                    "Median trials",
                    "Median CFO trials",
                    "Median active members",
                    "Median model bytes",
                    "Median repeated prediction s",
                ),
                (
                    (
                        task["name"],
                        LABELS[method],
                        f"{record['scored_cases']}/{record['fit_cases']}",
                        record["fits_at_minimum"],
                        record["fits_over_target"],
                        _num(record["timing"]["overrun_seconds"], 2),
                        _num(record["timing"]["search_seconds"], 2),
                        _num(record["portfolio_seconds"], 2),
                        _num(record["second_cycle_seconds"], 2),
                        _num(record["trials"]["trials"]["median"], 1),
                        _num(record["trials"]["cfo_trials"]["median"], 1),
                        _num(record["resources"]["members"]["median"], 1),
                        _num(record["resources"]["model_bytes"]["median"], 1),
                        _num(record["resources"]["warm_predict_seconds"]["median"], 6),
                    )
                    for task in tasks
                    for method, record in task["by_method"].items()
                ),
            )
        )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=MAIN_OUTPUT / "runs.json.gz")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    path, output = args.input, args.output or args.input.parent
    try:
        opener = gzip.open if path.suffix == ".gz" else Path.open
        with opener(path, "rt", encoding="utf-8") as handle:
            raw = _decode(handle.read())
        if raw["configuration"]["matrix"] == "smoke" and output.resolve().is_relative_to(
            MAIN_OUTPUT.resolve()
        ):
            parser.error("Use a separate output directory for smoke reports")
        audit_run(raw)
    except (EOFError, OSError, KeyError, TypeError, ValueError) as error:
        _write_json(output / "audit_errors.json", {"error": str(error), "source": str(path)})
        raise ValueError(f"Benchmark audit failed: {error}") from error

    paired, failures = _paired_rows(raw)
    summary = summarize_pairs(paired)
    output.mkdir(parents=True, exist_ok=True)
    summary.update(
        matrix=raw["configuration"]["matrix"],
        configuration_id=raw["configuration_id"],
        raw_file=relpath(path.resolve(), output.resolve()),
        raw_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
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
