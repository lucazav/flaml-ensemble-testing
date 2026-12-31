"""Rebuild paired results from the sealed public record without accessing raw data."""

from collections import defaultdict
from statistics import mean, median

import numpy as np
from scipy.stats import wilcoxon

from ..study69 import stats
from .panel import LOCK, OUT, read, sha
from .runner import ARMS, SCHEDULE, audit, selected


def estimates(points):
    """Keep both folds and all seeds in the same sampling unit."""
    changes = np.array([p["signed_improvement"] for p in points])
    rng = np.random.default_rng(stats.BOOTSTRAP_SEED)
    sample = rng.integers(len(points), size=(stats.BOOTSTRAP_REPEATS, len(points)))
    low, high = np.percentile(changes[sample].mean(axis=1), [2.5, 97.5])
    signs = np.array([p["practical_sign"] for p in points])
    netlo, nethi = np.percentile(signs[sample].mean(axis=1), [2.5, 97.5])
    loo = (changes.sum() - changes) / (len(points) - 1) if len(points) > 1 else np.array([None])
    return {
        "arm_mean": mean(p["arm_score"] for p in points),
        "comparator_mean": mean(p["comparator_score"] for p in points),
        "mean_improvement": changes.mean(),
        "median_improvement": median(changes),
        "mean_ci95_low": low,
        "mean_ci95_high": high,
        "net_win_rate_ci95_low": netlo,
        "net_win_rate_ci95_high": nethi,
        "leave_one_out_low": min(loo),
        "leave_one_out_high": max(loo),
    }


def compare(pairs):
    """Control the four primary multiclass tests as a single family."""
    summaries = []
    family = []
    for row in stats._comparisons(pairs):
        if row["scope"] == "classification":
            continue
        row.update(wilcoxon_p=None, holm_p=None, holm_family_size=None, superiority=None)
        points = [
            p
            for p in pairs
            if all(p[f] == row[f] for f in ("regime", "arm", "comparator"))
            and p["complete"]
            and row["scope"] in ("all", p["metric"])
            and (row["cohort"] != "matched_time_exploratory" or p["matched_time"])
        ]
        if len(points) != row["tasks"]:
            raise ValueError("Inconsistent timing cohort")
        if points and row["scope"] != "all":
            row.update(estimates(points))
        if row["arm"] == "fast" and row["scope"] == "log_loss" and row["cohort"] != "all_time_exploratory":
            changes = np.round([p["signed_improvement"] for p in points], 12)
            if points:
                row["wilcoxon_p"] = (
                    float(wilcoxon(changes, alternative="two-sided").pvalue) if np.any(changes) else 1.0
                )
            family.append(row)
        summaries.append(row)
    if len(family) != 4:
        raise ValueError("Missing primary contrasts")
    stats._holm(family)
    for row in family:
        row["superiority"] = bool(
            row["coverage"] == 1
            and row["mean_improvement"] > 0
            and row["net_win_rate_ci95_low"] > 0
            and row["holm_p"] < 0.05
            and (row["regime"] == "trials" or row["aggregate_time_matched"])
        )
    return summaries


def subsets(pairs, manifest):
    groups = defaultdict(list)
    for p in pairs:
        if p["regime"] == "time" and not p["matched_time"]:
            continue
        block = tuple(p[f] for f in ("regime", "arm", "comparator", "metric"))
        groups[(*block, "source", manifest[p["key"]]["group"])].append(p)
        if p["comparator"] == "stack":
            groups[(*block, "native_warning", str(p["comparator_warnings_sum"] > 0))].append(p)
    for (regime, arm, comparator, metric, group, level), points in sorted(groups.items()):
        yield dict(
            regime=regime,
            arm=arm,
            comparator=comparator,
            metric=metric,
            group=group,
            level=level,
            tasks=len(points),
            **stats._wtl([p["practical_sign"] for p in points]),
            mean_improvement=mean(p["signed_improvement"] for p in points),
        )


def write(name, rows, cols=None):
    if not cols:
        cols = list(dict.fromkeys(f for r in rows for f in r))
    stats._write_csv(OUT / (name + ".csv"), rows, cols)


def report():
    plans, records = audit()
    manifest = read(LOCK)["manifest"]
    values = read(OUT / "scores.json")
    scores = {tuple(row[:-1]): row[-1] for row in values["scores"]}
    if (
        values["schedule"] != sha(SCHEDULE)
        or len(scores) != len(values["scores"])
        or scores.keys() != {job for _, job in selected(plans)}
    ):
        raise ValueError("Scores do not correspond to the sealed selection")
    rows = []
    for regime, job in selected(plans):
        row = {k: v for k, v in records[job].items() if k not in ("version", "detail")}
        rows.append(dict(regime=regime, score=scores[job], **row))
    pairs, seeds = stats._dataset_pairs(*stats._group_runs(rows))
    pairs, seeds = (
        [r for r in table if r["arm"] in ARMS and r["comparator"] in ARMS] for table in (pairs, seeds)
    )
    if len(pairs) != 6 * len(manifest) or not all(p["complete"] for p in pairs):
        raise ValueError("Missing paired cases")
    summaries = compare(pairs)
    sources = []
    for meta in manifest.values():
        fields = (
            "key",
            "name",
            "metric",
            "target",
            "rows",
            "features",
            "classes",
            "min_class_count",
            "group",
            "url",
            "origin",
            "split_source",
            "test_rows_with_train_match",
            "notes",
        )
        sources.append(
            {k: meta[k] for k in fields}
            | {
                "input": meta["input_sha256"],
                "fold_0": meta["folds"][0]["sha256"],
                "fold_5": meta["folds"][5]["sha256"],
            }
        )
    write("sources", sources)
    write("runs", rows)
    write("datasets", pairs, stats.DATASET_FIELDS)
    write("seeds", seeds, stats.SEED_FIELDS)
    write("comparisons", summaries)
    write("subgroups", list(subsets(pairs, manifest)))
    print(
        "Verified",
        len(manifest),
        "datasets,",
        len(records),
        "fits,",
        len(scores),
        "distinct scores,",
        len(rows),
        "rows",
    )


if __name__ == "__main__":
    report()
