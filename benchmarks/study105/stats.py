"""Summarize selected fits for the 105-dataset weight ablation."""

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
from math import fsum, isclose, isfinite
from numbers import Integral, Real
from pathlib import Path
from statistics import mean, median

from ..study69 import stats as paired
from . import ARMS, CASES, OUT

REGIMES = ("trials", "time")
SEEDS = paired.SEEDS
CONTROLS = ("single", "original", "stack")
PRIMARY_CONTRASTS = tuple(("full", arm) for arm in CONTROLS)
ABLATION_CONTRASTS = (
    ("fast", "original"),
    ("guard", "fast"),
    ("continuous", "fast"),
    ("repeated", "fast"),
    ("metric", "continuous"),
    ("regularized", "metric"),
    ("repeat_reg", "regularized"),
    ("repeat_reg", "repeated"),
    ("stable", "repeat_reg"),
    ("full", "stable"),
    ("full", "fast"),
    ("blend", "fast"),
    ("blend", "stack"),
)
CONTRASTS = tuple(
    dict.fromkeys(
        [
            *((arm, control) for arm, control in product(ARMS, CONTROLS) if arm != control),
            *ABLATION_CONTRASTS,
        ]
    )
)

# Counts from the frozen study69 and confirm source tables.
PANEL_COUNTS = {
    "study69": {"roc_auc": 23, "log_loss": 23, "rmse": 23},
    "confirm": {"roc_auc": 9, "log_loss": 27},
}
SCOPES = (
    ("all", "all", "all"),
    *((metric, "all", metric) for metric in paired.METRICS),
    *((panel, panel, "all") for panel in PANEL_COUNTS),
    *((f"{panel}:{metric}", panel, metric) for panel, counts in PANEL_COUNTS.items() for metric in counts),
)
METADATA = ("panel", "name", "metric")
STAGES = ("search", "selection", "post", "repeat")
TIME_FIELDS = ("seconds", *STAGES)
INTEGER_FIELDS = ("fold", "seed", "trials", "members")
FLOAT_FIELDS = ("score", *TIME_FIELDS)
RUN_FIELDS = (
    "regime",
    "panel",
    "key",
    "name",
    "metric",
    "arm",
    "fold",
    "seed",
    "score",
    "seconds",
    "trials",
    "members",
    *STAGES,
)
PAIR_ID = ("regime", "arm", "comparator", "panel", "key", "name", "metric")
SIDE_FIELDS = (*(f"{field}_sum" for field in TIME_FIELDS), "trials_mean", "members_mean")
PAIR_FIELDS = (
    *(f"{side}_{field}" for side, field in product(paired.SOURCES, ("score", *SIDE_FIELDS))),
    "signed_improvement",
    "relative_loss_improvement",
    "margin_units",
    "practical_sign",
    "time_spread",
    "matched_time",
    "max_case_time_spread",
    "cases_within_5pct",
)
DATASET_FIELDS = (
    *PAIR_ID,
    "arm_cases",
    "comparator_cases",
    "complete",
    *PAIR_FIELDS,
    *(f"seed_{seed}_sign" for seed in SEEDS),
    "seed_reversal",
    "seeds_agree_with_pair",
)
SEED_FIELDS = (*PAIR_ID, "seed", *PAIR_FIELDS, "dataset_matched_time")


@dataclass
class StudySummary:
    comparisons: list[dict]
    datasets: list[dict]
    resources: list[dict]
    seeds: list[dict]


def read_runs(path=OUT / "runs.csv"):
    """Read the selected fits as typed records for :func:`summarize`."""
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        if not set(RUN_FIELDS).issubset(header) or len(set(header)) != len(header):
            raise ValueError(f"Invalid selected-run header in {path}.")
        rows = []
        for row in reader:
            try:
                if None in row or any(row[field] is None for field in RUN_FIELDS):
                    raise ValueError("Invalid column count")
                row.update({field: int(row[field]) for field in INTEGER_FIELDS})
                row.update({field: float(row[field]) for field in FLOAT_FIELDS})
            except (TypeError, ValueError) as error:
                raise ValueError(f"Malformed selected run in {path} at line {reader.line_num}.") from error
            rows.append(row)
    return rows


def _group_runs(rows):
    grouped = defaultdict(dict)
    datasets = {}
    for row in rows:
        if any(field not in row for field in RUN_FIELDS):
            raise ValueError("A selected run is missing required fields.")
        regime, key, arm = (row[field] for field in ("regime", "key", "arm"))
        panel, name, metric = (row[field] for field in METADATA)
        case = (row["fold"], row["seed"])
        if not all(isinstance(value, str) and value.strip() for value in (key, name)):
            raise ValueError("Selected runs require a nonempty dataset key and name.")
        if regime not in REGIMES or arm not in ARMS or metric not in PANEL_COUNTS.get(panel, {}):
            raise ValueError(f"Unexpected regime, arm, panel or metric for {key}.")
        if case not in CASES or any(
            not isinstance(value, Integral) or isinstance(value, bool) for value in case
        ):
            raise ValueError(f"Unexpected fold or seed for {key}.")
        if datasets.setdefault(key, (panel, name, metric)) != (panel, name, metric):
            raise ValueError(f"Dataset metadata varies across runs for {key}.")
        for field in FLOAT_FIELDS:
            value = row[field]
            if not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value) or value < 0:
                raise ValueError(f"Expected a nonnegative finite {field} for {key}.")
        if metric == "roc_auc" and row["score"] > 1:
            raise ValueError(f"Expected an AUC score in [0, 1] for {key}.")
        if row["seconds"] <= 0 or not isclose(
            fsum(row[field] for field in STAGES), row["seconds"], abs_tol=1e-8
        ):
            raise ValueError(f"Expected positive elapsed time equal to the timing components for {key}.")
        for field in ("trials", "members"):
            value = row[field]
            if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
                raise ValueError(f"Expected a positive integer {field} for {key}.")
        if regime == "trials" and row["trials"] != 15:
            raise ValueError(f"Expected 15 completed trials for a fixed-trial run of {key}.")
        group = grouped[regime, key, arm]
        if case in group:
            raise ValueError(f"Duplicate selected run for {(regime, key, arm, *case)}.")
        group[case] = row
    if not datasets:
        raise ValueError("No selected study runs were supplied.")
    counts = Counter((panel, metric) for panel, _, metric in datasets.values())
    for (panel, metric), count in counts.items():
        if count > PANEL_COUNTS[panel][metric]:
            raise ValueError(f"Too many datasets for {panel} / {metric}.")
    return grouped, dict(sorted(datasets.items()))


def _fit_totals(rows):
    return {
        **{f"{field}_sum": fsum(row[field] for row in rows) for field in TIME_FIELDS},
        "trials_mean": mean(int(row["trials"]) for row in rows) if rows else None,
        "members_mean": mean(int(row["members"]) for row in rows) if rows else None,
    }


def _pair(metric, left, right, cases, regime):
    sides = {}
    for label, source in zip(paired.SOURCES, (left, right), strict=True):
        rows = [source[case] for case in cases]
        sides[f"{label}_score"] = float(mean(float(row["score"]) for row in rows))
        sides.update({f"{label}_{field}": value for field, value in _fit_totals(rows).items()})
    spread, matched = paired._time_spread(
        sides["arm_seconds_sum"], sides["comparator_seconds_sum"], paired.TASK_TIME_SPREAD
    )
    case_gaps = [
        paired._time_spread(left[case]["seconds"], right[case]["seconds"], paired.TASK_TIME_SPREAD)
        for case in cases
    ]
    return {
        **sides,
        **paired._effect(metric, sides["arm_score"], sides["comparator_score"]),
        "time_spread": spread,
        "matched_time": matched if regime == "time" else None,
        "max_case_time_spread": max(value for value, _ in case_gaps),
        "cases_within_5pct": sum(within for _, within in case_gaps),
    }


def _dataset_pairs(grouped, datasets):
    pairs, seed_rows = [], []
    seed_cases = {seed: tuple(case for case in CASES if case[1] == seed) for seed in SEEDS}
    for regime, (arm, comparator) in product(REGIMES, CONTRASTS):
        for key, (panel, name, metric) in datasets.items():
            left = grouped.get((regime, key, arm), {})
            right = grouped.get((regime, key, comparator), {})
            complete = len(left) == len(right) == len(CASES)
            metadata = {
                "regime": regime,
                "arm": arm,
                "comparator": comparator,
                "key": key,
                "panel": panel,
                "name": name,
                "metric": metric,
            }
            pair = dict(metadata, arm_cases=len(left), comparator_cases=len(right), complete=complete)
            if complete:
                pair.update(_pair(metric, left, right, CASES, regime))
                signs = []
                for seed, cases in seed_cases.items():
                    result = _pair(metric, left, right, cases, regime)
                    seed_rows.append(
                        dict(metadata, seed=seed, dataset_matched_time=pair["matched_time"], **result)
                    )
                    pair[f"seed_{seed}_sign"] = result["practical_sign"]
                    signs.append(result["practical_sign"])
                pair["seed_reversal"] = 1 in signs and -1 in signs
                pair["seeds_agree_with_pair"] = all(sign == pair["practical_sign"] for sign in signs)
            pairs.append(pair)
    return pairs, seed_rows


def _scope_datasets(datasets):
    for scope, panel, metric in SCOPES:
        expected = sum(
            count
            for source, counts in PANEL_COUNTS.items()
            for measure, count in counts.items()
            if panel in ("all", source) and metric in ("all", measure)
        )
        keys = [
            key
            for key, (source, _, measure) in datasets.items()
            if panel in ("all", source) and metric in ("all", measure)
        ]
        yield (
            {
                "scope": scope,
                "panel": panel,
                "metric": metric,
                "eligible_tasks": expected,
                "observed_tasks": len(keys),
            },
            keys,
        )


def _pooled_time(points):
    left = fsum(point["arm_seconds_sum"] for point in points)
    right = fsum(point["comparator_seconds_sum"] for point in points)
    spread, within = paired._time_spread(left, right, paired.POOLED_TIME_SPREAD) if points else (None, None)
    return {
        "arm_seconds_sum": left,
        "comparator_seconds_sum": right,
        "pooled_time_ratio": left / right if points else None,
        "pooled_time_spread": spread,
        "pooled_time_within_2pct": within,
    }


def _estimates(points, metric):
    outcomes = paired._wtl([point["practical_sign"] for point in points])
    net = outcomes["wins"] - outcomes["losses"]
    low, high = paired._net_win_interval(points)
    # RMSE is in target units, which vary across regression datasets.
    comparable_scores = bool(points) and metric in ("roc_auc", "log_loss")
    result = {
        "tasks": len(points),
        **outcomes,
        "net_wins": net,
        "net_win_rate": net / len(points) if points else None,
        "net_win_rate_ci95_low": low,
        "net_win_rate_ci95_high": high,
        "arm_mean": mean(point["arm_score"] for point in points) if comparable_scores else None,
        "comparator_mean": mean(point["comparator_score"] for point in points) if comparable_scores else None,
        "mean_improvement": mean(point["signed_improvement"] for point in points)
        if comparable_scores
        else None,
        "median_margin_units": median(point["margin_units"] for point in points) if points else None,
        "seed_reversal_tasks": sum(point["seed_reversal"] for point in points),
        "all_seeds_agree_tasks": sum(point["seeds_agree_with_pair"] for point in points),
        **_pooled_time(points),
    }
    for side in paired.SOURCES:
        for field in ("trials_mean", "members_mean"):
            column = f"{side}_{field}"
            result[column] = mean(point[column] for point in points) if points else None
    for seed in SEEDS:
        counts = paired._wtl([point[f"seed_{seed}_sign"] for point in points])
        result.update({f"seed_{seed}_{label}": count for label, count in counts.items()})
    return result


def _comparisons(pairs, scopes):
    indexed = {(p["regime"], p["arm"], p["comparator"], p["key"]): p for p in pairs}
    comparisons, family = [], []
    for regime, (arm, comparator), (scope, keys) in product(REGIMES, CONTRASTS, scopes):
        group = [indexed[regime, arm, comparator, key] for key in keys]
        complete = [point for point in group if point["complete"]]
        matched = [point for point in complete if point["matched_time"]]
        timed = regime == "time"
        expected = scope["eligible_tasks"]
        all_paired = len(complete) == expected
        overall_matched = (
            all_paired and len(matched) == expected and _pooled_time(complete)["pooled_time_within_2pct"]
        )
        cohorts = (
            (("all_time", complete), ("matched_time", matched)) if timed else (("fixed_trials", complete),)
        )
        for cohort, points in cohorts:
            primary = (
                scope["scope"] == "all" and cohort != "all_time" and (arm, comparator) in PRIMARY_CONTRASTS
            )
            row = {
                "regime": regime,
                "arm": arm,
                "comparator": comparator,
                **scope,
                "cohort": cohort,
                "causal_ablation": (arm, comparator) in ABLATION_CONTRASTS,
                "primary": primary,
                "complete_tasks": len(complete),
                "matched_tasks": len(matched) if timed else None,
                "complete_panel": all_paired,
                "coverage": len(points) / expected,
                "time_qualified_coverage": len(matched) / expected if timed else None,
                "matched_coverage_among_complete": len(matched) / len(complete)
                if timed and complete
                else None,
                "overall_time_matched": overall_matched if timed else None,
                **_estimates(points, scope["metric"]),
                "wilcoxon_p": paired._wilcoxon_p(points) if primary else None,
                "holm_p": None,
                "holm_family_size": None,
                "directional_improvement": None,
            }
            if primary:
                family.append(row)
            comparisons.append(row)
    paired._holm(family)
    for row in family:
        row["directional_improvement"] = (
            row["complete_panel"]
            and (row["regime"] == "trials" or row["overall_time_matched"])
            and row["net_win_rate_ci95_low"] > 0
            and row["holm_p"] < 0.05
        )
    return comparisons


def _resources(grouped, scopes):
    for regime, arm, (scope, keys) in product(REGIMES, ARMS, scopes):
        datasets = [grouped.get((regime, key, arm), {}) for key in keys]
        rows = [group[case] for group in datasets for case in CASES if case in group]
        trials = [int(row["trials"]) for row in rows]
        yield {
            "regime": regime,
            "arm": arm,
            **scope,
            "complete_tasks": sum(len(group) == len(CASES) for group in datasets),
            "expected_fits": scope["eligible_tasks"] * len(CASES),
            "fits": len(rows),
            **_fit_totals(rows),
            "trials_sum": sum(trials),
            "trials_median": median(trials) if trials else None,
            "trials_min": min(trials, default=None),
            "trials_max": max(trials, default=None),
            "single_member_fits": sum(row["members"] == 1 for row in rows),
        }


def summarize(rows):
    """Build the four report tables from selected fits with natural outer scores.

    A dataset enters a contrast only when both arms have all six cases. Time
    cohorts retain complete pairs with and without the per-dataset 5% filter.
    ``overall_time_matched`` requires every expected pair and the 2% pooled
    check. The primary time tests use the time-qualified cohort. Every primary
    contrast retains its place in the six-test Holm family, including when a
    test has no complete pairs. Bootstrap intervals resample complete dataset
    outcomes within metrics. Resource totals cover every observed selected fit.
    """
    grouped, datasets = _group_runs(rows)
    pairs, seeds = _dataset_pairs(grouped, datasets)
    scopes = list(_scope_datasets(datasets))
    return StudySummary(_comparisons(pairs, scopes), pairs, list(_resources(grouped, scopes)), seeds)


def write_reports(rows, out=OUT):
    """Write comparisons.csv, datasets.csv, resources.csv and seeds.csv."""
    summary = summarize(rows)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    paired._write_csv(out / "comparisons.csv", summary.comparisons, tuple(summary.comparisons[0]))
    paired._write_csv(out / "datasets.csv", summary.datasets, DATASET_FIELDS)
    paired._write_csv(out / "resources.csv", summary.resources, tuple(summary.resources[0]))
    paired._write_csv(out / "seeds.csv", summary.seeds, SEED_FIELDS)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=OUT / "runs.csv")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    write_reports(read_runs(args.runs), args.out)


if __name__ == "__main__":
    main()
