"""Summarize paired, fixed-trial and matched-time results for the 69-task study."""

import csv
from collections import defaultdict
from itertools import product
from math import fsum, isfinite
from numbers import Integral, Real
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy.stats import wilcoxon

METRICS = ("roc_auc", "log_loss", "rmse")
SCOPES = (*METRICS, "classification", "all")
SEEDS = (42, 137, 2026)
CASES = frozenset(product((0, 5), SEEDS))
VOTES = (
    "reference",
    "fast",
    "ensemble",
    "diversity",
    "corrective",
    "bootstrap",
    "cost",
    "conditional",
    "combined",
)
STACKS = ("stack", "scaled")
CONTRASTS = (
    *(
        (arm, comparator)
        for arm, comparator in product(VOTES, (*STACKS, "reference", "fast"))
        if arm != comparator and (arm, comparator) != ("reference", "fast")
    ),
    ("scaled", "stack"),
    ("diversity", "ensemble"),
)
SOURCES = ("arm", "comparator")
PAIR_METADATA = ("regime", "arm", "comparator", "key", "name", "metric")
PAIR_FIELDS = (
    *(
        f"{side}_{field}"
        for side in SOURCES
        for field in ("score", "seconds_sum", "trials_mean", "members_mean", "warnings_sum")
    ),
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
    *PAIR_METADATA,
    "arm_cases",
    "comparator_cases",
    "complete",
    *PAIR_FIELDS,
    *(f"seed_{seed}_sign" for seed in SEEDS),
    "seed_reversal",
    "seeds_agree_with_pair",
)
SEED_FIELDS = (*PAIR_METADATA, "seed", *PAIR_FIELDS, "dataset_matched_time")
TASK_TIME_SPREAD = 0.05
POOLED_TIME_SPREAD = 0.02
BOOTSTRAP_REPEATS = 10_000
BOOTSTRAP_SEED = 2026


def _supports(arm, metric):
    return (arm != "scaled" or metric != "rmse") and (arm != "corrective" or metric != "roc_auc")


def _group_runs(rows):
    grouped = defaultdict(dict)
    datasets = {}
    regimes = set()
    for row in rows:
        regime, key, arm = (row[field] for field in ("regime", "key", "arm"))
        metric, name = (row[field] for field in ("metric", "name"))
        case = (row["fold"], row["seed"])
        if (
            regime not in {"trials", "time"}
            or arm not in (*VOTES, *STACKS)
            or metric not in METRICS
            or not _supports(arm, metric)
            or case not in CASES
            or not all(isinstance(value, Integral) and not isinstance(value, bool) for value in case)
        ):
            raise ValueError(f"Unexpected study arm, regime, metric or fold/seed for {key}.")
        if datasets.setdefault(key, (name, metric)) != (name, metric):
            raise ValueError(f"Dataset metadata varies across runs for {key}.")
        for field in ("score", "seconds"):
            value = row[field]
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError(f"Expected a finite {field} for {key}.")
        if row["score"] < 0 or (metric == "roc_auc" and row["score"] > 1) or row["seconds"] <= 0:
            raise ValueError(f"Expected a valid score and positive elapsed time for {key}.")
        for field, minimum in (("trials", 1), ("members", 1), ("warnings", 0)):
            value = row[field]
            if not isinstance(value, Integral) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"Expected an integer {field} of at least {minimum} for {key}.")
        group = grouped[regime, key, arm]
        if case in group:
            raise ValueError(f"Duplicate selected run for {(regime, key, arm, *case)}.")
        group[case] = row
        regimes.add(regime)
    if not datasets:
        raise ValueError("No selected study runs were supplied.")
    return grouped, datasets, regimes


def _effect(metric, arm, comparator):
    """Return natural signed improvement, relative loss improvement and margin units."""
    if metric == "roc_auc":
        signed = arm - comparator
        relative = None
        units = signed / 0.001
    else:
        signed = comparator - arm
        relative = signed / comparator if comparator else None
        # Any positive loss is worse than a perfect baseline. Such effects
        # have tied largest magnitude in the signed-rank test.
        units = relative / 0.01 if relative is not None else (float("-inf") if arm > 0 else 0.0)
    rounded = round(units, 12) if isfinite(units) else units
    return {
        "signed_improvement": signed,
        "relative_loss_improvement": relative,
        "margin_units": rounded,
        "practical_sign": int(rounded > 1) - int(rounded < -1),
    }


def _time_spread(first, second, tolerance):
    # Compare against the inclusive limit without rounding a ratio near the boundary.
    return max(first, second) / min(first, second) - 1, max(first, second) <= min(first, second) * (
        1 + tolerance
    )


def _pair(metric, left, right, cases):
    result = {}
    for label, source in zip(SOURCES, (left, right), strict=True):
        observations = [source[case] for case in sorted(cases)]
        result[f"{label}_score"] = float(mean(row["score"] for row in observations))
        result[f"{label}_seconds_sum"] = fsum(row["seconds"] for row in observations)
        result[f"{label}_trials_mean"] = float(mean(int(row["trials"]) for row in observations))
        result[f"{label}_members_mean"] = float(mean(int(row["members"]) for row in observations))
        result[f"{label}_warnings_sum"] = sum(int(row["warnings"]) for row in observations)
    spread, matched = _time_spread(
        result["arm_seconds_sum"], result["comparator_seconds_sum"], TASK_TIME_SPREAD
    )
    case_timing = [
        _time_spread(left[case]["seconds"], right[case]["seconds"], TASK_TIME_SPREAD) for case in cases
    ]
    return {
        **result,
        **_effect(metric, result["arm_score"], result["comparator_score"]),
        "time_spread": spread,
        "matched_time": matched,
        "max_case_time_spread": max(value for value, _ in case_timing),
        "cases_within_5pct": sum(within for _, within in case_timing),
    }


def _dataset_pairs(grouped, datasets, regimes):
    pairs, seed_rows = [], []
    for regime, (arm, comparator) in product(("trials", "time"), CONTRASTS):
        if regime not in regimes:
            continue
        for key, (name, metric) in sorted(datasets.items()):
            if not (_supports(arm, metric) and _supports(comparator, metric)):
                continue
            left = grouped[regime, key, arm]
            right = grouped[regime, key, comparator]
            complete = left.keys() == CASES == right.keys()
            metadata = {
                "regime": regime,
                "arm": arm,
                "comparator": comparator,
                "key": key,
                "name": name,
                "metric": metric,
            }
            pair = dict(metadata, arm_cases=len(left), comparator_cases=len(right), complete=complete)
            if complete:
                pair.update(_pair(metric, left, right, CASES))
                seeds = {}
                for seed in SEEDS:
                    cases = [case for case in CASES if case[1] == seed]
                    result = _pair(metric, left, right, cases)
                    seeds[seed] = result["practical_sign"]
                    # Scope of the matched subset is fixed using all six cases.
                    result["dataset_matched_time"] = pair["matched_time"] if regime == "time" else None
                    result["matched_time"] = result["matched_time"] if regime == "time" else None
                    seed_rows.append(dict(metadata, seed=seed, **result))
                pair.update({f"seed_{seed}_sign": sign for seed, sign in seeds.items()})
                pair["seed_reversal"] = 1 in seeds.values() and -1 in seeds.values()
                pair["seeds_agree_with_pair"] = all(sign == pair["practical_sign"] for sign in seeds.values())
                if regime == "trials":
                    pair["matched_time"] = None
            pairs.append(pair)
    return pairs, seed_rows


def _in_scope(metric, scope):
    return scope == "all" or scope == metric or (scope == "classification" and metric != "rmse")


def _wtl(signs):
    return {"wins": signs.count(1), "ties": signs.count(0), "losses": signs.count(-1)}


def _net_win_interval(points):
    """Percentile interval resampling datasets within each metric, with fixed stratum sizes."""
    if not points:
        return None, None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    net = np.zeros(BOOTSTRAP_REPEATS, dtype=int)
    for metric in METRICS:
        signs = [point["practical_sign"] for point in points if point["metric"] == metric]
        if signs:
            counts = _wtl(signs)
            # Sampling outcomes from the empirical counts is equivalent to
            # sampling datasets with replacement when each contributes one sign.
            distribution = np.array(list(counts.values())) / len(signs)
            sample = rng.multinomial(len(signs), distribution, size=len(net))
            net += sample[:, 0] - sample[:, 2]
    lo, hi = np.percentile(net / len(points), [2.5, 97.5])
    return float(lo), float(hi)


def _summary(points):
    signs = [point["practical_sign"] for point in points]
    outcomes = _wtl(signs)
    net = outcomes["wins"] - outcomes["losses"]
    low, high = _net_win_interval(points)
    summary = {
        "tasks": len(points),
        **outcomes,
        "net_wins": net,
        "net_win_rate": net / len(points) if points else None,
        "net_win_rate_ci95_low": low,
        "net_win_rate_ci95_high": high,
        "median_margin_units": median(point["margin_units"] for point in points) if points else None,
        "seed_reversal_tasks": sum(point["seed_reversal"] for point in points),
        "all_seeds_agree_tasks": sum(point["seeds_agree_with_pair"] for point in points),
    }
    for seed in SEEDS:
        counts = _wtl([point[f"seed_{seed}_sign"] for point in points])
        summary.update({f"seed_{seed}_{label}": count for label, count in counts.items()})
    for label in SOURCES:
        summary[f"{label}_seconds_sum"] = fsum(point[f"{label}_seconds_sum"] for point in points)
        summary[f"{label}_warnings_sum"] = sum(point[f"{label}_warnings_sum"] for point in points)
        for field in ("trials_mean", "members_mean"):
            summary[f"{label}_{field}"] = (
                mean(point[f"{label}_{field}"] for point in points) if points else None
            )
    if points:
        first, second = (summary[f"{side}_seconds_sum"] for side in SOURCES)
        spread, within = _time_spread(first, second, POOLED_TIME_SPREAD)
        summary.update(
            pooled_time_ratio=first / second, pooled_time_spread=spread, pooled_time_within_2pct=within
        )
    else:
        summary.update(pooled_time_ratio=None, pooled_time_spread=None, pooled_time_within_2pct=None)
    return summary


def _wilcoxon_p(points):
    differences = [point["margin_units"] for point in points]
    if not differences:
        return None
    if not any(differences):
        return 1.0
    return float(wilcoxon(differences, alternative="two-sided").pvalue)


def _holm(family):
    order = sorted(family, key=lambda row: 1.0 if row["wilcoxon_p"] is None else row["wilcoxon_p"])
    running = 0.0
    for remaining, row in zip(range(len(order), 0, -1), order, strict=True):
        row["holm_family_size"] = len(order)
        value = row["wilcoxon_p"]
        if value is not None:
            running = max(running, min(value * remaining, 1.0))
            row["holm_p"] = running


def _comparisons(pairs):
    grouped = defaultdict(list)
    for pair in pairs:
        grouped[pair["regime"], pair["arm"], pair["comparator"]].append(pair)
    summaries, family = [], []
    for (regime, arm, comparator), group in grouped.items():
        for scope in SCOPES:
            eligible = [pair for pair in group if _in_scope(pair["metric"], scope)]
            if not eligible:
                continue
            complete = [pair for pair in eligible if pair["complete"]]
            matched = [pair for pair in complete if pair["matched_time"]]
            cohorts = [("fixed_trials", complete)]
            if regime == "time":
                cohorts = [("all_time_exploratory", complete), ("matched_time_exploratory", matched)]
            for cohort, points in cohorts:
                row = {
                    "regime": regime,
                    "arm": arm,
                    "comparator": comparator,
                    "scope": scope,
                    "cohort": cohort,
                    "eligible_tasks": len(eligible),
                    "complete_tasks": len(complete),
                    "matched_tasks": len(matched) if regime == "time" else None,
                    "coverage": len(points) / len(eligible),
                    "matched_coverage_among_complete": len(matched) / len(complete)
                    if regime == "time" and complete
                    else None,
                    **_summary(points),
                    "wilcoxon_p": None,
                    "holm_p": None,
                    "holm_family_size": None,
                }
                if (
                    cohort == "matched_time_exploratory"
                    and scope == "all"
                    and arm in VOTES
                    and comparator in STACKS
                ):
                    row["wilcoxon_p"] = _wilcoxon_p(points)
                    family.append(row)
                row["aggregate_time_matched"] = (
                    cohort == "matched_time_exploratory" and row["pooled_time_within_2pct"] is True
                    if regime == "time"
                    else None
                )
                summaries.append(row)
    _holm(family)
    return summaries


def _write_csv(path, rows, columns):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_reports(rows, out: Path):
    """Write datasets.csv, comparisons.csv and seeds.csv from selected study fits.

    Compare complete paired tasks after averaging both folds and all seeds. The
    time tables show all completed tasks and the subset within 5% paired task
    time, with the pooled 2% timing check and coverage of the eligible scope.
    Wilcoxon and Holm statistics are exploratory and use matched data for each
    vote/stack comparison across its full eligible metric scope. Empty tests
    keep their place in the family without a p-value. Intervals describe net
    win rates on the observed panel under resampling within metric strata.
    """
    grouped, datasets, regimes = _group_runs(rows)
    pairs, seeds = _dataset_pairs(grouped, datasets, regimes)
    comparisons = _comparisons(pairs)
    out.mkdir(exist_ok=True, parents=True)
    _write_csv(out / "datasets.csv", pairs, DATASET_FIELDS)
    _write_csv(out / "comparisons.csv", comparisons, list(comparisons[0]))
    _write_csv(out / "seeds.csv", seeds, SEED_FIELDS)
