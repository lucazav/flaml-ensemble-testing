"""Summarize paired results for the adaptive shortlist methods on 105 datasets."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from math import fsum, isclose, isfinite
from numbers import Integral, Real
from pathlib import Path
from statistics import median

from ..study69 import stats as paired
from ..study105 import stats as weights
from . import ARMS, CASES, NEW, OUT

REGIMES = weights.REGIMES
SEEDS = weights.SEEDS
PANEL_COUNTS = weights.PANEL_COUNTS
CONTRASTS = tuple((arm, comparator) for arm, comparator in product(NEW, ARMS) if arm != comparator)
PRIMARY_CONTROLS = ("single", "fast", "stack", "repeated", "vote5")
PRIMARY_CONTRASTS = tuple(("adaptive", comparator) for comparator in PRIMARY_CONTROLS)


def read_runs(path=OUT / "runs.csv"):
    """Read the selected adaptive fits in the shared study CSV format."""
    return weights.read_runs(path)


def _group_runs(rows):
    grouped = defaultdict(dict)
    datasets = {}
    for row in rows:
        if any(field not in row for field in weights.RUN_FIELDS):
            raise ValueError("A selected run is missing required fields.")
        regime, key, arm = (row[field] for field in ("regime", "key", "arm"))
        panel, name, metric = (row[field] for field in weights.METADATA)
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
        for field in weights.FLOAT_FIELDS:
            value = row[field]
            if not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value) or value < 0:
                raise ValueError(f"Expected a nonnegative finite {field} for {key}.")
        if metric == "roc_auc" and row["score"] > 1:
            raise ValueError(f"Expected an AUC score in [0, 1] for {key}.")
        if row["seconds"] <= 0 or not isclose(
            fsum(row[field] for field in weights.STAGES), row["seconds"], abs_tol=1e-8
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
        raise ValueError("No selected adaptive runs were supplied.")
    counts = Counter((panel, metric) for panel, _, metric in datasets.values())
    for (panel, metric), count in counts.items():
        if count > PANEL_COUNTS[panel][metric]:
            raise ValueError(f"Too many datasets for {panel} / {metric}.")
    return grouped, dict(sorted(datasets.items()))


def _dataset_pairs(grouped, datasets):
    pairs, seeds = [], []
    seed_cases = {seed: tuple(case for case in CASES if case[1] == seed) for seed in SEEDS}
    for regime, (arm, comparator) in product(REGIMES, CONTRASTS):
        for key, (panel, name, metric) in datasets.items():
            left = grouped.get((regime, key, arm), {})
            right = grouped.get((regime, key, comparator), {})
            complete = len(left) == len(right) == len(CASES)
            identity = {
                "regime": regime,
                "arm": arm,
                "comparator": comparator,
                "key": key,
                "panel": panel,
                "name": name,
                "metric": metric,
            }
            pair = dict(identity, arm_cases=len(left), comparator_cases=len(right), complete=complete)
            if complete:
                pair.update(weights._pair(metric, left, right, CASES, regime))
                signs = []
                for seed, cases in seed_cases.items():
                    result = weights._pair(metric, left, right, cases, regime)
                    signs.append(result["practical_sign"])
                    pair[f"seed_{seed}_sign"] = result["practical_sign"]
                    seeds.append(
                        dict(identity, seed=seed, dataset_matched_time=pair["matched_time"], **result)
                    )
                pair["seed_reversal"] = 1 in signs and -1 in signs
                pair["seeds_agree_with_pair"] = all(sign == pair["practical_sign"] for sign in signs)
            pairs.append(pair)
    return pairs, seeds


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
            len(matched) == expected and weights._pooled_time(matched)["pooled_time_within_2pct"]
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
                **weights._estimates(points, scope["metric"]),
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
            **weights._fit_totals(rows),
            "trials_sum": sum(trials),
            "trials_median": median(trials) if trials else None,
            "trials_min": min(trials, default=None),
            "trials_max": max(trials, default=None),
            "single_member_fits": sum(row["members"] == 1 for row in rows),
        }


def summarize(rows):
    """Build paired dataset, seed, resource and aggregate reports.

    Both arms must have all six fits for a dataset to enter a comparison.
    Timed comparisons retain all complete pairs and separately report pairs
    within the per-dataset 5% limit. The pooled 2% check uses the two selected
    methods' actual elapsed times. Holm adjustment covers all ten primary
    tests, including any with missing pairs. Only complete panels can meet
    the criteria for a directional claim.
    """
    grouped, datasets = _group_runs(rows)
    pairs, seeds = _dataset_pairs(grouped, datasets)
    scopes = list(weights._scope_datasets(datasets))
    return weights.StudySummary(_comparisons(pairs, scopes), pairs, list(_resources(grouped, scopes)), seeds)


def write_reports(rows, out=OUT):
    """Write comparisons.csv, datasets.csv, resources.csv and seeds.csv."""
    summary = summarize(rows)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    paired._write_csv(out / "comparisons.csv", summary.comparisons, tuple(summary.comparisons[0]))
    paired._write_csv(out / "datasets.csv", summary.datasets, weights.DATASET_FIELDS)
    paired._write_csv(out / "resources.csv", summary.resources, tuple(summary.resources[0]))
    paired._write_csv(out / "seeds.csv", summary.seeds, weights.SEED_FIELDS)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=OUT / "runs.csv")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    write_reports(read_runs(args.runs), args.out)


if __name__ == "__main__":
    main()
