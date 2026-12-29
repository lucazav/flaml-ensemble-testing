"""Audit the new OpenML panel and compare the same tasks at different budgets."""

import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

from . import data, validation_midpoint
from .run import _write_json
from .summary import TOLERANCE, _direction, _win_tie_loss
from .timed import METHODS, SEEDS
from .timed_report import (
    LABELS,
    METRICS,
    TASK_LIMIT,
    _line,
    _wtl,
    comparisons,
    paired_rows,
    spread,
    summarize,
    tables,
)
from .validation import LEVELS, OUTPUT, PANEL, SOURCES, TASKS, budgets, check_panel
from .validation_view import explorer, overview

LIMITS = PANEL["min_trials"], PANEL["max_trials"]
LARGE_ROWS = 40000
PRIMARY = 2
PAIRS = ("vote_vs_single", "vote_vs_stack", "stack_vs_single")


def matched_pairs(tasks):
    """Keep tasks with comparable fit times for just the two methods in each comparison."""
    counts = {}
    for pair in PAIRS:
        methods = pair.split("_vs_")
        matched = [t for t in tasks if spread({m: t["seconds"][m] for m in methods}) <= TASK_LIMIT]
        counts[pair] = comparisons(matched)[pair]
    return counts


def check_run(raw, level):
    """Match the realized design to the frozen panel, including source identity."""
    check_panel(data._MANIFEST)
    config = raw["configuration"]
    expected = validation_midpoint.budgets() if level == validation_midpoint.LEVEL else budgets(level)
    if (
        config.get("level") != level
        or (config["min_trials"], config["max_trials"]) != LIMITS
        or config["methods"] != list(METHODS)
        or config["budgets"] != {str(k): b for k, b in expected.items()}
    ):
        raise ValueError(f"Incorrect settings for the {level}x run")
    rows = paired_rows(raw, tasks=TASKS, budgets=expected, limits=LIMITS)
    for block in raw["blocks"]:
        source = SOURCES[block["task_id"]]
        identity = {"version": 1, "source": source, "split": PANEL["split"]}
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
        if digest != block["fingerprint"]:
            raise ValueError("Block does not match the prespecified OpenML source")
        if any(r["train_rows"] + r["test_rows"] != source["rows"] for r in block["rows"]):
            raise ValueError("Wrong number of rows for the dataset")
        if any(
            sum(r["test_rows"] for r in block["rows"] if r["seed"] == seed) != source["rows"]
            for seed in SEEDS
        ):
            raise ValueError("Test partitions do not sum to the dataset size")
    return rows


def results_by_level(folder, include_midpoint=False):
    samples, summaries = {}, {}
    previous_config = None
    levels = (*LEVELS, validation_midpoint.LEVEL) if include_midpoint else LEVELS
    for level in levels:
        raw = json.loads((folder / f"{level}x" / "runs.json").read_text(encoding="utf-8"))
        config = {k: v for k, v in raw["configuration"].items() if k not in ("level", "budgets")}
        if level == validation_midpoint.LEVEL:
            # Compare the shared training code after accounting for the extra runner.
            config["source_sha256"] = config["source_sha256"].copy()
            if not config["source_sha256"].pop("benchmarks/validation_midpoint.py", None):
                raise ValueError("Missing midpoint runner fingerprint")
        if previous_config is not None and config != previous_config:
            raise ValueError("Configuration changed between budgets")
        previous_config = config
        rows = check_run(raw, level)
        samples[level] = rows
        stats = summarize(rows, limits=LIMITS)
        stats["configuration_id"] = raw["configuration_id"]
        stats["large_task_counts"] = comparisons(
            [t for t in stats["tasks"] if SOURCES[t["task_id"]]["rows"] >= LARGE_ROWS]
        )
        stats["without_phishing"] = comparisons([t for t in stats["tasks"] if t["task_id"] != 359971])
        stats["pairwise_within_5pct"] = matched_pairs(stats["tasks"])
        summaries[level] = stats
    return samples, summaries


def budget_changes(summaries):
    """Count dataset improvements when increasing only the nominal time allowance."""
    changes = {}
    for low, high in combinations(LEVELS, 2):
        before = summaries[low]["tasks"]
        after = summaries[high]["tasks"]
        if [t["task_id"] for t in before] != [t["task_id"] for t in after]:
            raise ValueError("Unpaired task IDs across levels")
        deltas = {
            m: [_direction(a["metric"]) * (b[m] - a[m]) for a, b in zip(before, after, strict=True)]
            for m in METHODS
        }
        changes[f"{low}x_to_{high}x"] = {m: _win_tie_loss(d) for m, d in deltas.items()}
    return changes


def level_table(stats):
    keys = PAIRS
    rows = [
        "# External validation across training budgets",
        "",
        (
            "[Findings](REPORT.md) · [Explore by seed](explore.html) · [Paired records](paired.csv) · "
            "[Protocol](../../benchmarks/VALIDATION_PROTOCOL.md)"
        ),
        "",
        "## Paired results",
        "",
        (
            "Each cell counts task wins / ties / losses for the first method. Each task contributes one "
            f"mean over ten official outer folds and three HPO seeds. The primary level is {PRIMARY}×. Click a "
            "level to inspect exact task scores, timing and seed variability."
        ),
        "",
        "| Budget | Vote vs FLAML | Vote vs Stack | Stack vs FLAML | Vote vs FLAML on ≥40k rows | Vote vs Stack on ≥40k rows |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for level, s in stats.items():
        rows.append(
            _line(
                [
                    f"[{level}×]({level}x/TABLES.md)",
                    *(_wtl(s["task_counts"][k]) for k in keys),
                    *(_wtl(s["large_task_counts"][k]) for k in keys[:2]),
                ]
            )
        )
    rows += [
        "",
        "## Sensitivity to realized training time",
        "",
        (
            "The prespecified filter requires all three totals on a dataset to agree within 5%. "
            "An additional exploratory filter applies the same threshold to just the two methods "
            "being compared. The denominator for each cell is the sum of its wins, ties and losses."
        ),
        "",
        "| Budget | Filter | Vote vs FLAML | Vote vs Stack | Stack vs FLAML |",
        "|---|---|---:|---:|---:|",
    ]
    for level, s in stats.items():
        for label, counts in [
            ("All three", s["within_5pct"]["counts"]),
            ("Pair only", s["pairwise_within_5pct"]),
        ]:
            rows.append(_line([f"{level}×", label, *(_wtl(counts[k]) for k in keys)]))
    rows += [
        "",
        "## Sensitivity to repeated predictors",
        "",
        (
            "PhishingWebsites is the only task with exact training feature matches for over half of "
            "its test rows. The following comparison keeps the other eight tasks. "
            "[Input checks](data_checks.csv) cover the full panel."
        ),
        "",
        "| Budget | Vote vs FLAML | Vote vs Stack | Stack vs FLAML |",
        "|---|---:|---:|---:|",
    ]
    for level, s in stats.items():
        rows.append(
            _line(
                [
                    f"{level}×",
                    *(_wtl(s["without_phishing"][k]) for k in keys),
                ]
            )
        )
    rows += [
        "",
        "## Rank and compute",
        "",
        (
            "Lower mean rank is better. Ties split the corresponding ranks. Times are the sum of 270 full "
            "fits per method and level. The target is shared by the three methods at each level. "
            "The last column counts tasks where the three totals differ by at most 5%."
        ),
        "",
        "| Level | Method | Mean rank | First outright | Fit seconds | Target | Mean trials | Median trials | Matched tasks |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for level, s in stats.items():
        for m in METHODS:
            rows.append(
                _line(
                    [
                        f"{level}×",
                        LABELS[m],
                        f"{s['mean_ranks'][m]:.3f}",
                        s["first_place"][m],
                        f"{s['seconds'][m]:.2f}",
                        f"{s['target_seconds']:.1f}",
                        f"{s['trials'][m]['mean']:.2f}",
                        f"{s['trials'][m]['median']:.1f}",
                        f"{s['within_5pct']['tasks']}/{len(TASKS)}",
                    ]
                )
            )
    rows += [
        "",
        "## Prediction cost",
        "",
        (
            "Each time is the mean in milliseconds for one prediction on a complete outer test fold. "
            "The number of rows varies by dataset. The member count includes each distinct configuration once. "
            "Prediction time is separate from the training budget."
        ),
        "",
        "| Budget | FLAML (ms) | Stack (ms) | Vote (ms) | Mean vote members |",
        "|---|---:|---:|---:|---:|",
    ]
    for level, s in stats.items():
        rows.append(
            _line(
                [
                    f"{level}×",
                    *(f"{1000 * s['mean_seconds'][m + '_predict_seconds']:.2f}" for m in METHODS),
                    f"{s['members']:.2f}",
                ]
            )
        )
    rows += [
        "",
        "## Value of additional time",
        "",
        "Counts show improved / tied / worsened task means for each method as its budget increases.",
        "",
        "| Increase | FLAML | Stack | Vote |",
        "|---|---:|---:|---:|",
    ]
    for label, change in budget_changes(stats).items():
        rows.append(_line([label.replace("_to_", " → "), *(_wtl(change[m]) for m in METHODS)]))
    rows += [
        "",
        "## Scores at every level",
        "",
        (
            "The nominal seconds per fit apply to all three methods. Each dataset and method has a "
            "shared account of 30 fits at each level. Bold denotes the best score within 1e-10. "
            "Positive deltas favor the vote. The metrics have different units."
        ),
        "",
        "| Dataset | Rows | Metric | Level | Seconds | FLAML | Stack | Vote | Δ vs FLAML | Δ vs Stack |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, t in enumerate(TASKS):
        source = SOURCES[t]
        direction = _direction(source["metric"])
        for level, s in stats.items():
            task = s["tasks"][i]
            best = max(direction * task[m] for m in METHODS)
            scores = [
                f"**{task[m]:.6f}**" if best - direction * task[m] <= TOLERANCE else f"{task[m]:.6f}"
                for m in METHODS
            ]
            deltas = [direction * (task["vote"] - task[m]) for m in ("single", "stack")]
            rows.append(
                _line(
                    [
                        f"[{task['name']}](https://www.openml.org/t/{t})",
                        f"{source['rows']:,}",
                        METRICS[task["metric"]],
                        f"{level}×",
                        f"{budgets(level)[t]['seconds_per_fit']:.1f}",
                        *scores,
                        *(f"{v:+.6f}" if abs(v) > TOLERANCE else "0" for v in deltas),
                    ]
                )
            )
    rows += [
        "",
        "## Sensitivity to the search seed",
        "",
        (
            "Each row compares the nine means obtained using only that seed. The time accounts span "
            "all seeds on each dataset. A single seed can therefore use a different share of the total."
        ),
        "",
        "| Level | Seed | Vote vs FLAML | Vote vs Stack | Stack vs FLAML |",
        "|---|---:|---:|---:|---:|",
    ]
    for level, s in stats.items():
        for seed, counts in s["by_seed"].items():
            rows.append(
                _line(
                    [
                        f"{level}×",
                        seed,
                        *(_wtl(counts[k]) for k in keys),
                    ]
                )
            )
    rows += [
        "",
        "## Median paired differences",
        "",
        (
            "For each dataset take the median of 30 differences between scores from the same fold "
            "and seed. These counts use the sign of that median in the direction of improvement. "
            "The main analysis above uses task means."
        ),
        "",
        "| Budget | Vote vs FLAML | Vote vs Stack | Stack vs FLAML |",
        "|---|---:|---:|---:|",
    ]
    for level, s in stats.items():
        rows.append(_line([f"{level}×", *(_wtl(s["median_counts"][k]) for k in keys)]))
    return "\n".join([*rows, ""])


def _write_pairs(path, samples):
    fields = ["level", *next(iter(samples.values()))[0]]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for level, rows in samples.items():
            writer.writerows({"level": level, **r} for r in rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=OUTPUT)
    parser.add_argument("--midpoint", action="store_true", help="Also audit the separate 1.5× supplement")
    args = parser.parse_args(argv)
    folder = args.results
    samples, stats = results_by_level(folder, args.midpoint)
    for level, summary in stats.items():
        destination = folder / f"{level}x"
        _write_json(destination / "summary.json", summary)
        title = f"External validation at {level}× budget"
        links = (
            "[Study findings](../REPORT.md) · [All levels](../TABLES.md) · [Paired records](../paired.csv)"
        )
        if level == validation_midpoint.LEVEL:
            title = "Exploratory 1.5× budget"
            links = (
                "[Study findings](../REPORT.md) · [Supplement design](../../../benchmarks/VALIDATION_SUPPLEMENT.md)"
                " · [Paired records](paired.csv)"
            )
            _write_pairs(destination / "paired.csv", {level: samples[level]})
        (destination / "TABLES.md").write_text(tables(summary, title=title, links=links), encoding="utf-8")
        print(f"{level}x: verified {len(samples[level])} paired cases, total spread {summary['spread']:.2%}")
    # Preserve the three prespecified levels even when the supplement is available.
    stats = {k: stats[k] for k in LEVELS}
    _write_pairs(folder / "paired.csv", {k: samples[k] for k in LEVELS})
    (folder / "TABLES.md").write_text(level_table(stats), encoding="utf-8")
    (folder / "overview.svg").write_text(overview(stats), encoding="utf-8")
    (folder / "explore.html").write_text(explorer(stats), encoding="utf-8")


if __name__ == "__main__":
    main()
