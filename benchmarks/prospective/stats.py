"""Report every eligible ordered pair with ten prespecified primary tests."""

from collections import defaultdict
from itertools import permutations
from math import fsum, isclose, isfinite
from statistics import mean, median

from scipy.stats import rankdata

from ..study69 import stats as paired
from ..study105 import stats as base
from ..study105.archive import require
from . import ARMS, CASES, OUT, PRIMARY, REGIMES, arms
from .panel import FROZEN, read

SCOPES = ("all", "classification", *paired.METRICS)


def eligible(scope, metric):
    return scope in ("all", metric) or (scope == "classification" and metric != "rmse")


def groups(rows, inventory):
    """Reject missing cases, ineligible methods and changed task identities."""
    grouped = defaultdict(dict)
    for row in rows:
        key, arm, regime = row["key"], row["arm"], row["regime"]
        case = (row["fold"], row["seed"])
        m = inventory[key]
        require(
            (row["metric"], row["name"]) == (m["metric"], m["name"])
            and regime in REGIMES
            and case in CASES
            and arm in arms(m["metric"]),
            "Unexpected case",
        )
        require(
            all(isfinite(row[k]) and row[k] >= 0 for k in base.FLOAT_FIELDS)
            and row["seconds"] > 0
            and isclose(row["seconds"], fsum(row[k] for k in base.STAGES))
            and (row["metric"] != "roc_auc" or row["score"] <= 1)
            and 1 <= row["members"] <= row["trials"] <= 144
            and row["trials"] >= 3
            and (regime != "trials" or row["trials"] == 15),
            "Invalid fit",
        )
        group = grouped[regime, key, arm]
        require(case not in group, "Duplicate fit")
        group[case] = row
    for key, m in inventory.items():
        for arm in arms(m["metric"]):
            for regime in REGIMES:
                require(set(grouped[regime, key, arm]) == set(CASES), "Missing fold or seed")
    return grouped


def contrast(grouped, inventory, regime, arm, comparator):
    pairs, seeds = [], []
    for key, m in sorted(inventory.items()):
        metric = m["metric"]
        if not {arm, comparator}.issubset(arms(metric)):
            continue
        left, right = [grouped[regime, key, a] for a in (arm, comparator)]
        meta = {
            "regime": regime,
            "arm": arm,
            "comparator": comparator,
            "key": key,
            "name": m["name"],
            "metric": metric,
        }
        point = meta | base._pair(metric, left, right, CASES, regime)
        signs = []
        for seed in paired.SEEDS:
            result = base._pair(metric, left, right, [case for case in CASES if case[1] == seed], regime)
            seeds.append(meta | {"seed": seed, "dataset_matched_time": point["matched_time"]} | result)
            point[f"seed_{seed}_sign"] = result["practical_sign"]
            signs.append(result["practical_sign"])
        point["seed_reversal"] = 1 in signs and -1 in signs
        point["seeds_agree_with_pair"] = all(s == point["practical_sign"] for s in signs)
        pairs.append(point)
    return pairs, seeds


def rank_balance(points):
    """Positive minus negative rank sums for the two-sided signed-rank test."""
    diffs = [p["margin_units"] for p in points if p["margin_units"]]
    ranks = rankdata([abs(d) for d in diffs], method="average")
    return fsum(rank if diff > 0 else -rank for rank, diff in zip(ranks, diffs, strict=True))


def comparisons(points):
    for scope in SCOPES:
        cohort = [p for p in points if eligible(scope, p["metric"])]
        if not cohort:
            continue
        first = cohort[0]
        method = {name: first[name] for name in ("regime", "arm", "comparator")}
        primary = scope == "all" and first["arm"] == "adaptive" and first["comparator"] in PRIMARY
        stats = base._estimates(cohort, scope)
        qualified = first["regime"] == "trials" or (
            all(p["matched_time"] for p in cohort) and stats["pooled_time_within_2pct"]
        )
        yield method | {
            "scope": scope,
            **stats,
            "worst_spread": max(p["time_spread"] for p in cohort),
            "worst_case_spread": max(p["max_case_time_spread"] for p in cohort),
            "cases_within_5pct": sum(p["cases_within_5pct"] for p in cohort),
            "datasets_within_5pct": sum(p["time_spread"] <= 0.05 for p in cohort),
            "qualified": qualified,
            "primary": primary,
            "signed_rank_balance": rank_balance(cohort) if primary else None,
            "wilcoxon_p": paired._wilcoxon_p(cohort) if primary else None,
            "holm_p": None,
            "holm_family_size": None,
            "improvement": None,
        }


def resources(rows):
    for regime in REGIMES:
        for arm in ARMS:
            for scope in SCOPES:
                group = [
                    r
                    for r in rows
                    if r["regime"] == regime and r["arm"] == arm and eligible(scope, r["metric"])
                ]
                if not group:
                    continue
                counts = [r["trials"] for r in group]
                yield {
                    "regime": regime,
                    "arm": arm,
                    "scope": scope,
                    "fits": len(group),
                    "tasks": len(group) // len(CASES),
                    **base._fit_totals(group),
                    "trials_median": median(counts),
                    "trials_min": min(counts),
                    "trials_max": max(counts),
                    "rechecked_mean": mean(int(r["rechecked"]) for r in group),
                    "additional_fits": 2 * sum(int(r["rechecked"]) for r in group),
                    "screening_sum": fsum(float(r["screening"]) for r in group),
                    "convergence_cases": sum(int(r["warnings"]) > 0 for r in group),
                    "single_member_cases": sum(r["members"] == 1 for r in group),
                }


def summarize(rows, inventory):
    grouped = groups(rows, inventory)
    summaries, datasets, seeds = [], [], []
    for regime in REGIMES:
        for arm, comparator in permutations(ARMS, 2):
            pairs, details = contrast(grouped, inventory, regime, arm, comparator)
            datasets.extend(pairs)
            seeds.extend(details)
            summaries.extend(comparisons(pairs))
    primary = [r for r in summaries if r["primary"]]
    require(len(primary) == 10, "Wrong comparison family")
    paired._holm(primary)
    for r in primary:
        r["improvement"] = (
            r["qualified"]
            and r["signed_rank_balance"] > 0
            and r["net_win_rate_ci95_low"] > 0
            and r["holm_p"] < 0.05
        )
    return {
        "comparisons": summaries,
        "datasets": datasets,
        "seeds": seeds,
        "resources": list(resources(rows)),
    }


def main():
    tables = summarize(base.read_runs(OUT / "runs.csv"), read(FROZEN)["manifest"])
    for name, rows in tables.items():
        paired._write_csv(OUT / f"{name}.csv", rows, tuple(rows[0]))
    for r in tables["comparisons"]:
        if r["primary"]:
            print(
                *(r[k] for k in ("regime", "comparator", "wins", "ties", "losses", "holm_p", "improvement"))
            )


if __name__ == "__main__":
    main()
