"""Recalculate prospective study comparisons from sealed case-level scores and clocks."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import permutations
from math import fsum, isclose, isfinite
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import rankdata, wilcoxon

REGIMES = ("trials", "time")
METRICS = ("roc_auc", "log_loss", "rmse")
SCOPES = ("all", "classification", *METRICS)
CASES = tuple((fold, seed) for fold in (0, 5) for seed in (42, 137, 2026))
ARMS = ("single", "original", "fast", "adaptive", "repeated", "stack", "scaled")
PRIMARY_CONTROLS = ("single", "fast", "repeated", "stack", "scaled")
DEFAULT_RESULTS = Path(__file__).resolve().parents[2] / "results" / "prospective"


@dataclass(frozen=True)
class Fit:
    score: float
    seconds: float


@dataclass(frozen=True)
class Pair:
    metric: str
    units: float
    left_seconds: float
    right_seconds: float
    individual_spread: float
    individual_matched: int

    @property
    def outcome(self):
        return int(self.units > 1) - int(self.units < -1)


def read_runs(folder):
    with (folder / "frozen.json").open(encoding="utf-8") as source:
        frozen = json.load(source)
    inventory = frozen["manifest"]
    if not inventory or tuple(map(tuple, frozen["cases"])) != CASES:
        raise ValueError("Missing tasks or unexpected outer fold and seed inventory")

    results = defaultdict(dict)
    searches = {}
    with (folder / "runs.csv").open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            key, regime, arm = (row[k] for k in ("key", "regime", "arm"))
            task = inventory[key]
            metric = task["metric"]
            fold, seed = int(row["fold"]), int(row["seed"])
            case = (fold, seed)
            if (
                metric not in METRICS
                or (row["metric"], row["name"]) != (metric, task["name"])
                or regime not in REGIMES
                or case not in CASES
                or arm not in ARMS
                or (metric == "rmse" and arm == "scaled")
            ):
                raise ValueError(f"Unexpected fit for {regime}, {key}, {arm}, {case}")
            if (
                row["input"] != task["input_sha256"]
                or row["split"] != task["folds"][fold]["sha256"]
                or not row["library"]
                or searches.setdefault((key, case), row["library"]) != row["library"]
            ):
                raise ValueError(f"Changed input, split or search at {key}, {case}")

            score, seconds = float(row["score"]), float(row["seconds"])
            components = [float(row[k]) for k in ("search", "selection", "repeat", "post")]
            trials, members = int(row["trials"]), int(row["members"])
            if (
                not all(isfinite(x) and x >= 0 for x in (score, seconds, *components))
                or (metric == "roc_auc" and score > 1)
                or seconds <= 0
                or not isclose(seconds, fsum(components), rel_tol=1e-10, abs_tol=1e-12)
                or not (3 <= trials <= 144 and 1 <= members <= trials)
                or (regime == "trials" and trials != 15)
            ):
                raise ValueError(f"Invalid score, clock or fit size at {regime}, {key}, {arm}, {case}")
            result = results[regime, key, arm]
            if case in result:
                raise ValueError(f"Duplicate fit at {regime}, {key}, {arm}, {case}")
            result[case] = Fit(score, seconds)

    for key, task in inventory.items():
        for regime in REGIMES:
            for arm in ARMS:
                if arm == "scaled" and task["metric"] == "rmse":
                    continue
                if set(results[regime, key, arm]) != set(CASES):
                    raise ValueError(f"Missing cases for {regime}, {key}, {arm}")
    return inventory, results


def time_spread(left, right):
    return max(left, right) / min(left, right) - 1


def within(left, right, tolerance):
    return max(left, right) <= min(left, right) * (1 + tolerance)


def effect_units(metric, left, right):
    if metric == "roc_auc":
        return round((left - right) / 0.001, 12)
    if right == 0:
        return -float("inf") if left > 0 else 0.0
    return round(((right - left) / right) / 0.01, 12)


def pair(metric, left, right):
    a = [left[case] for case in CASES]
    b = [right[case] for case in CASES]
    clocks = [(first.seconds, second.seconds) for first, second in zip(a, b, strict=True)]
    return Pair(
        metric,
        effect_units(metric, mean(fit.score for fit in a), mean(fit.score for fit in b)),
        fsum(fit.seconds for fit in a),
        fsum(fit.seconds for fit in b),
        max(time_spread(first, second) for first, second in clocks),
        sum(within(first, second, 0.05) for first, second in clocks),
    )


def timing(points, regime):
    left = fsum(point.left_seconds for point in points)
    right = fsum(point.right_seconds for point in points)
    pooled_match = within(left, right, 0.02)
    dataset_matches = sum(within(p.left_seconds, p.right_seconds, 0.05) for p in points)
    return {
        "tasks": len(points),
        "arm_seconds_sum": left,
        "comparator_seconds_sum": right,
        "pooled_time_ratio": left / right,
        "pooled_time_spread": time_spread(left, right),
        "pooled_time_within_2pct": pooled_match,
        "worst_spread": max(time_spread(p.left_seconds, p.right_seconds) for p in points),
        "worst_case_spread": max(p.individual_spread for p in points),
        "cases_within_5pct": sum(p.individual_matched for p in points),
        "datasets_within_5pct": dataset_matches,
        "qualified": regime == "trials" or (dataset_matches == len(points) and pooled_match),
    }


def bootstrap(points):
    generator = np.random.default_rng(2026)
    net = np.zeros(10000, dtype=int)
    for metric in METRICS:
        distribution = Counter(p.outcome for p in points if p.metric == metric)
        size = sum(distribution.values())
        if size:
            probabilities = [distribution[sign] / size for sign in (1, 0, -1)]
            draws = generator.multinomial(size, probabilities, size=len(net))
            net += draws[:, 0] - draws[:, 2]
    return tuple(map(float, np.quantile(net / len(points), [0.025, 0.975])))


def primary_results(points):
    signs = Counter(p.outcome for p in points)
    units = np.asarray([p.units for p in points])
    nonzero = units[units != 0]
    ranks = rankdata(np.abs(nonzero), method="average")
    low, high = bootstrap(points)
    return {
        "wins": signs[1],
        "ties": signs[0],
        "losses": signs[-1],
        "net_wins": signs[1] - signs[-1],
        "net_win_rate": (signs[1] - signs[-1]) / len(points),
        "net_win_rate_ci95_low": low,
        "net_win_rate_ci95_high": high,
        "wilcoxon_p": float(wilcoxon(units, alternative="two-sided").pvalue) if nonzero.size else 1.0,
        "signed_rank_balance": float(np.dot(ranks, np.sign(nonzero))),
    }


def comparisons(inventory, runs):
    computed = {}
    for regime in REGIMES:
        for arm, comparator in permutations(ARMS, 2):
            points = []
            for key, task in sorted(inventory.items()):
                metric = task["metric"]
                if metric == "rmse" and "scaled" in (arm, comparator):
                    continue
                points.append(pair(metric, runs[regime, key, arm], runs[regime, key, comparator]))
            for scope in SCOPES:
                scoped = [
                    p
                    for p in points
                    if scope in ("all", p.metric) or (scope == "classification" and p.metric != "rmse")
                ]
                if not scoped:
                    continue
                primary = scope == "all" and arm == "adaptive" and comparator in PRIMARY_CONTROLS
                row = timing(scoped, regime) | {"primary": primary}
                if primary:
                    row.update(primary_results(scoped))
                computed[regime, arm, comparator, scope] = row

    family = sorted((row for row in computed.values() if row["primary"]), key=lambda r: r["wilcoxon_p"])
    if len(family) != 10:
        raise ValueError(f"Expected ten primary tests, found {len(family)}")
    adjusted = 0.0
    for i, row in enumerate(family):
        adjusted = max(adjusted, min(1.0, row["wilcoxon_p"] * (len(family) - i)))
        row["holm_p"] = adjusted
        row["holm_family_size"] = len(family)
        row["improvement"] = (
            row["qualified"]
            and row["signed_rank_balance"] > 0
            and row["net_win_rate_ci95_low"] > 0
            and adjusted < 0.05
        )
    return computed


def verify(computed, path):
    observed = {}
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            key = tuple(row[name] for name in ("regime", "arm", "comparator", "scope"))
            if key in observed:
                raise ValueError(f"Duplicate comparison {key}")
            observed[key] = row
    if observed.keys() != computed.keys():
        raise ValueError(
            f"Comparison coverage differs: missing {computed.keys() - observed.keys()}, extra {observed.keys() - computed.keys()}"
        )
    for key, result in computed.items():
        for column, expected in result.items():
            actual = observed[key][column]
            if isinstance(expected, float):
                absolute = 0.0 if column in ("wilcoxon_p", "holm_p") else 1e-14
                matches = isclose(float(actual), expected, rel_tol=1e-12, abs_tol=absolute)
            else:
                matches = actual == str(expected)
            if not matches:
                raise ValueError(f"{key} {column}: independently computed {expected}, published {actual}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", nargs="?", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args(argv)
    inventory, runs = read_runs(args.results_dir)
    computed = comparisons(inventory, runs)
    verify(computed, args.results_dir / "comparisons.csv")
    print(f"Verified {len(inventory)} datasets, ten primary tests and {len(computed)} timing comparisons.")
    for (regime, _, comparator, _), row in computed.items():
        if row["primary"]:
            low, high = row["net_win_rate_ci95_low"], row["net_win_rate_ci95_high"]
            matched, tasks = row["datasets_within_5pct"], row["tasks"]
            print(
                f"{regime:6s} adaptive vs {comparator:8s} "
                f"{row['wins']}/{row['ties']}/{row['losses']} W/T/L, "
                f"CI [{low:.3f}, {high:.3f}], Holm p={row['holm_p']:.6g}, "
                f"rank balance={row['signed_rank_balance']:.1f}, "
                f"{matched}/{tasks} within 5%, pooled gap={row['pooled_time_spread']:.3%}, "
                f"improvement={row['improvement']}"
            )


if __name__ == "__main__":
    main()
