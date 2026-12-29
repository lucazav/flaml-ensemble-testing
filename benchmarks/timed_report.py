"""Audit and summarize the three independent timed fits per fold and HPO seed."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median, stdev

from .data import TASKS
from .run import _digest, _write_json
from .summary import TOLERANCE, _direction, _ranks, _win_tie_loss
from .timed import BUDGETS, CASES, MAX_TRIALS, METHODS, MIN_TRIALS, SEEDS, allowance

RULES = (*METHODS, "auto")
COMPARISONS = (
    ("vote", "single"),
    ("stack", "single"),
    ("vote", "stack"),
    ("auto", "single"),
    ("auto", "stack"),
)
LABELS = {"single": "FLAML", "stack": "Stack", "vote": "Vote", "auto": "Auto"}
METRICS = {"roc_auc": "AUC ↑", "log_loss": "Log loss ↓", "rmse": "RMSE ↓"}
TASK_LIMIT = 0.05
GLOBAL_LIMIT = 0.02


def spread(seconds):
    """Fractional excess of the slowest procedure over the fastest."""
    return max(seconds.values()) / min(seconds.values()) - 1


def check_row(row, method, metric, target, limits=(MIN_TRIALS, MAX_TRIALS)):
    if not isclose(row["target_seconds"], target, abs_tol=1e-10):
        raise ValueError("The charged training time does not reproduce the next allowance")
    if not limits[0] <= row["trials"] <= limits[1]:
        raise ValueError("Trial count outside protocol")
    if min(row["post_seconds"], row["search_seconds"]) <= 0 or not isclose(
        row["seconds"], row["post_seconds"] + row["search_seconds"], abs_tol=1e-10
    ):
        raise ValueError("Inconsistent elapsed times")
    if not isfinite(row["score"]) or row["predict_seconds"] < 0:
        raise ValueError("Invalid prediction record")
    if method == "stack" and len(row["stack"]["learners"]) < 2:
        raise ValueError("Native stacking was not fitted")
    if method != "vote":
        return
    if row["selection_seconds"] + row["refit_seconds"] > row["post_seconds"] or not (
        0 < row["candidates"] <= min(50, row["trials"])
    ):
        raise ValueError("Invalid vote timing or pool size")
    n = row["positions"]
    if not 1 <= n <= len(row["trajectory"]) == 15 or any(
        not 0 <= t < row["trials"] for t in row["trajectory"]
    ):
        raise ValueError("Invalid trajectory")
    counts = Counter(row["trajectory"][:n])
    if {str(t): count / n for t, count in counts.items()} != row["weights"]:
        raise ValueError("Weights differ from the selected frequencies")
    delta = _direction(metric) * (row["validation_vote"] - row["validation_single"])
    vote = delta > 1e-15 + 1e-14 * abs(row["validation_single"])
    if row["strategy"] != ("vote" if vote else "single") or row["auto_score"] != (
        row["score"] if vote else row["shared_single_score"]
    ):
        raise ValueError("Automatic choice does not follow validation")


def paired_rows(raw, *, tasks=None, budgets=None, limits=(MIN_TRIALS, MAX_TRIALS)):
    tasks = TASKS if tasks is None else tasks
    budgets = BUDGETS if budgets is None else budgets
    config = raw["configuration"]
    if _digest(config) != raw["configuration_id"] or config["seeds"] != list(SEEDS):
        raise ValueError("Run configuration mismatch")
    root = Path(__file__).resolve().parents[1]
    for name, digest in config["source_sha256"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Training source changed since the experiment: {name}")
    blocks = {(b["task_id"], b["method"]): b for b in raw["blocks"]}
    if len(blocks) != len(raw["blocks"]) or set(blocks) != {(t, m) for t in tasks for m in METHODS}:
        raise ValueError("Expected a complete set of independent timed blocks")
    paired = []
    for task, (name, metric) in tasks.items():
        by_method = {m: blocks[task, m] for m in METHODS}
        if len({b["fingerprint"] for b in by_method.values()}) != 1:
            raise ValueError("Data fingerprint mismatch")
        nominal = budgets[task]["seconds_per_fit"]
        for method, block in by_method.items():
            rows = block["rows"]
            if (
                block["name"] != name
                or block["metric"] != metric
                or [(r["fold"], r["seed"]) for r in rows] != CASES
            ):
                raise ValueError(f"Unexpected fold and seed design for {name} {method}")
            for i, row in enumerate(rows):
                check_row(row, method, metric, allowance(nominal, rows[:i]), limits)
        for i, (fold, seed) in enumerate(CASES):
            models = {m: by_method[m]["rows"][i] for m in METHODS}
            if len({(r["train_rows"], r["test_rows"]) for r in models.values()}) != 1:
                raise ValueError("Outer partition sizes differ")
            vote = models["vote"]
            paired.append(
                {
                    "task_id": task,
                    "name": name,
                    "metric": metric,
                    "fold": fold,
                    "seed": seed,
                    "nominal_seconds": nominal,
                    **{m: r["score"] for m, r in models.items()},
                    "auto": vote["auto_score"],
                    "vote_single": vote["shared_single_score"],
                    "auto_choice": vote["strategy"],
                    "members": len(vote["weights"]),
                    "prefix_size": vote["positions"],
                    **{
                        f"{m}_{k}": r[k]
                        for k in ("trials", "seconds", "search_seconds", "post_seconds", "predict_seconds")
                        for m, r in models.items()
                    },
                    "selection_seconds": vote["selection_seconds"],
                    "extra_refit_seconds": vote["refit_seconds"],
                    "spread": spread({m: r["seconds"] for m, r in models.items()}),
                }
            )
    return paired


def comparisons(rows):
    """Compare same-task predictions or means without pooling different scores."""
    return {
        f"{a}_vs_{b}": _win_tie_loss([_direction(r["metric"]) * (r[a] - r[b]) for r in rows])
        for a, b in COMPARISONS
    }


def score_mean(rows):
    return {"metric": rows[0]["metric"], **{m: mean(r[m] for r in rows) for m in RULES}}


def task_means(rows):
    by_seed = {str(s): score_mean([r for r in rows if r["seed"] == s]) for s in SEEDS}
    by_fold = [score_mean([r for r in rows if r["fold"] == f]) for f in range(10)]
    scores = score_mean(by_fold)
    metric = scores["metric"]
    seconds = {m: sum(r[f"{m}_seconds"] for r in rows) for m in METHODS}
    return {
        "task_id": rows[0]["task_id"],
        "name": rows[0]["name"],
        "vote_single": mean(r["vote_single"] for r in rows),
        **scores,
        "ranks": _ranks({m: scores[m] for m in METHODS}, _direction(metric)),
        "median_paired_deltas": {
            f"{a}_vs_{b}": median(_direction(metric) * (r[a] - r[b]) for r in rows) for a, b in COMPARISONS
        },
        "seed_means": by_seed,
        "seed_sd": {m: stdev(s[m] for s in by_seed.values()) for m in RULES},
        "delta_vs_single": {m: _direction(metric) * (scores[m] - scores["single"]) for m in RULES[1:]},
        "mean_trials": {m: mean(r[f"{m}_trials"] for r in rows) for m in METHODS},
        "target_seconds": sum(r["nominal_seconds"] for r in rows),
        "seconds": seconds,
        "spread": spread(seconds),
        "auto_votes": sum(r["auto_choice"] == "vote" for r in rows),
        "fold_counts": comparisons(by_fold),
        "individual_counts": comparisons(rows),
    }


def summarize(rows, *, limits=(MIN_TRIALS, MAX_TRIALS)):
    tasks = [
        task_means([r for r in rows if r["task_id"] == task])
        for task in dict.fromkeys(r["task_id"] for r in rows)
    ]
    matched = [t for t in tasks if t["spread"] <= TASK_LIMIT]
    seconds = {m: sum(t["seconds"][m] for t in tasks) for m in METHODS}
    target = sum(t["target_seconds"] for t in tasks)
    trials = {m: [r[f"{m}_trials"] for r in rows] for m in METHODS}
    fold_counts = {
        key: {k: sum(t["fold_counts"][key][k] for t in tasks) for k in ("wins", "ties", "losses")}
        for key in comparisons(rows)
    }
    within_10pct = [r for r in rows if r["spread"] <= 0.1]
    return {
        "tolerance": TOLERANCE,
        "tasks": tasks,
        "task_counts": comparisons(tasks),
        "first_place": {m: sum(t["ranks"][m] == 1 for t in tasks) for m in METHODS},
        "median_counts": {
            key: _win_tie_loss([t["median_paired_deltas"][key] for t in tasks]) for key in comparisons(rows)
        },
        "vote_vs_shared_single": _win_tie_loss(
            [_direction(t["metric"]) * (t["vote"] - t["vote_single"]) for t in tasks]
        ),
        "shared_vs_independent_single": _win_tie_loss(
            [_direction(t["metric"]) * (t["vote_single"] - t["single"]) for t in tasks]
        ),
        "fold_counts": fold_counts,
        "individual_counts": comparisons(rows),
        "by_seed": {str(s): comparisons([t["seed_means"][str(s)] for t in tasks]) for s in SEEDS},
        "by_metric": {m: comparisons([t for t in tasks if t["metric"] == m]) for m in METRICS},
        "mean_ranks": {m: mean(t["ranks"][m] for t in tasks) for m in METHODS},
        "within_5pct": {"tasks": len(matched), "counts": comparisons(matched)},
        "seconds": seconds,
        "target_seconds": target,
        "spread": spread(seconds),
        "within_2pct_overall": spread(seconds) <= GLOBAL_LIMIT,
        "deviations": {m: seconds[m] / target - 1 for m in METHODS},
        "median_fit_spread": median(r["spread"] for r in rows),
        "paired_fits_within_10pct": len(within_10pct),
        "within_10pct_individual_counts": comparisons(within_10pct),
        "per_seed_seconds": {
            str(s): {m: sum(r[f"{m}_seconds"] for r in rows if r["seed"] == s) for m in METHODS}
            for s in SEEDS
        },
        "fit_plus_predict": {m: seconds[m] + sum(r[f"{m}_predict_seconds"] for r in rows) for m in METHODS},
        "mean_seconds": {k: mean(r[k] for r in rows) for k in rows[0] if k.endswith("_seconds")},
        "trials": {
            m: {
                "mean": mean(v),
                "median": median(v),
                "min": min(v),
                "max": max(v),
                "sum": sum(v),
                "at_min": v.count(limits[0]),
                "at_max": v.count(limits[1]),
            }
            for m, v in trials.items()
        },
        "auto_votes": sum(t["auto_votes"] for t in tasks),
        "members": mean(r["members"] for r in rows),
    }


def _wtl(counts):
    return "/".join(str(counts[k]) for k in ("wins", "ties", "losses"))


def _line(items):
    return "| " + " | ".join(str(item) for item in items) + " |"


def tables(summary, *, title="Timed benchmark tables", links=None):
    tasks = summary["tasks"]
    lines = [
        f"# {title}",
        "",
        links
        or "[Study findings](REPORT.md) · [Paired records](paired.csv) · [Protocol](../../benchmarks/TIME_PROTOCOL.md)",
        "",
        "## Outer test scores",
        "",
        (
            "Each cell is the mean across ten official folds after averaging the three search seeds per fold. "
            "Positive deltas favor the vote against the indicated control. Bold indicates the best of the "
            "three independent fits. Auto is a secondary rule within the Vote fit."
        ),
        "",
        "| Dataset | Metric | FLAML | Stack | Vote | Auto | Δ vs FLAML | Δ vs Stack | Auto chose vote |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t in tasks:
        direction = _direction(t["metric"])
        best = max(t[m] * direction for m in METHODS)
        scores = [
            f"**{t[m]:.6f}**" if best - direction * t[m] <= TOLERANCE else f"{t[m]:.6f}" for m in METHODS
        ]
        deltas = [direction * (t["vote"] - t[m]) for m in ("single", "stack")]
        lines.append(
            _line(
                [
                    f"[{t['name']}](https://www.openml.org/t/{t['task_id']})",
                    METRICS[t["metric"]],
                    *scores,
                    f"{t['auto']:.6f}",
                    *(f"{v:+.6f}" if abs(v) > TOLERANCE else "0" for v in deltas),
                    f"{t['auto_votes']}/30",
                ]
            )
        )
    lines += [
        "",
        "## Paired comparisons",
        "",
        (
            "Counts are wins / ties / losses for the first method. The tolerance is 1e-10. "
            "The 5% column keeps datasets where the largest measured total is within 5% of the smallest. "
            "The last column counts individual fold and seed combinations."
        ),
        "",
        "| Comparison | Tasks | Within 5% | Folds after averaging seeds | Individual pairs |",
        "|---|---:|---:|---:|---:|",
    ]
    for a, b in COMPARISONS:
        key = f"{a}_vs_{b}"
        lines.append(
            _line(
                [
                    f"{LABELS[a]} vs {LABELS[b]}",
                    _wtl(summary["task_counts"][key]),
                    _wtl(summary["within_5pct"]["counts"][key]),
                    _wtl(summary["fold_counts"][key]),
                    _wtl(summary["individual_counts"][key]),
                ]
            )
        )
    lines += [
        "",
        "## Wins / ties / losses across task means",
        "",
        "| Subset | Vote vs FLAML | Stack vs FLAML | Vote vs Stack | Auto vs FLAML | Auto vs Stack |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, group in [(f"Seed {s}", v) for s, v in summary["by_seed"].items()] + [
        (METRICS[m], v) for m, v in summary["by_metric"].items()
    ]:
        lines.append(_line([name, *(_wtl(group[f"{a}_vs_{b}"]) for a, b in COMPARISONS)]))
    lines += [
        "",
        "## Compute and completed trials",
        "",
        (
            "Targets and actuals are total elapsed fit seconds for 30 fits of each method. "
            "Spread is the slowest divided by the fastest minus one. Trial counts are means per fit."
        ),
        "",
        "| Dataset | Target | FLAML | Stack | Vote | Spread | FLAML trials | Stack trials | Vote trials |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t in [
        *tasks,
        summary | {"name": "**All**", "mean_trials": {m: summary["trials"][m]["mean"] for m in METHODS}},
    ]:
        lines.append(
            _line(
                [
                    t["name"],
                    f"{t['target_seconds']:.2f}",
                    *(f"{t['seconds'][m]:.2f}" for m in METHODS),
                    f"{t['spread']:.2%}",
                    *(f"{t['mean_trials'][m]:.1f}" for m in METHODS),
                ]
            )
        )
    lines += [
        "",
        "## Time by search seed",
        "",
        (
            "Each cell sums the training seconds of one method under that seed. Each time account "
            "covers all seeds for one dataset, so the columns can differ within a single row."
        ),
        "",
        "| Seed | FLAML | Stack | Vote |",
        "|---|---:|---:|---:|",
    ]
    for seed, times in summary["per_seed_seconds"].items():
        lines.append(_line([seed, *(f"{times[m]:.2f}" for m in METHODS)]))
    lines += [
        "",
        "## Variability across seeds",
        "",
        (
            "Each entry is the sample standard deviation of the three per-seed test means, in the task's metric. "
            "The same test folds recur across seeds. This quantity is descriptive."
        ),
        "",
        "| Dataset | FLAML | Stack | Vote | Auto |",
        "|---|---:|---:|---:|---:|",
    ]
    lines.extend(_line([t["name"], *(f"{t['seed_sd'][m]:.6f}" for m in RULES)]) for t in tasks)
    lines += [
        "",
        "## Effect of combining models within the same search",
        "",
        (
            "Shared winner is the single winner from the Vote fit. Its search had to leave time for selection "
            "and extra refits. Positive differences favor the first method. This exploratory comparison "
            "separates the change from combining models and the change in the underlying search."
        ),
        "",
        "| Dataset | Shared winner | Vote vs shared winner | Shared winner vs FLAML |",
        "|---|---:|---:|---:|",
    ]
    for t in tasks:
        direction = _direction(t["metric"])
        within = direction * (t["vote"] - t["vote_single"])
        search = direction * (t["vote_single"] - t["single"])
        lines.append(_line([t["name"], f"{t['vote_single']:.6f}", f"{within:+.6f}", f"{search:+.6f}"]))
    return "\n".join([*lines, ""])


def chart(summary):
    """Show the trade-off between search effort and construction of the final model."""
    totals = summary["seconds"]
    scale = 445 / max(*totals.values(), summary["target_seconds"])
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="532" viewBox="0 0 960 532" role="img">',
        "<title>Measured training time and paired dataset outcomes</title>",
        '<rect width="960" height="532" rx="14" fill="#f7f9fc"/>',
        '<g font-family="system-ui, sans-serif" fill="#183249" font-size="15">',
        '<text x="26" y="39" font-size="23" font-weight="700">How the three methods spent their time</text>',
        (
            f'<text x="26" y="69">Total fit seconds across {len(summary["tasks"])} datasets. '
            f"Target per method {summary['target_seconds']:,.0f} s.</text>"
        ),
    ]

    def legend(x, y, color, label):
        svg.append(f'<rect x="{x}" y="{y - 11}" width="12" height="12" fill="{color}"/>')
        svg.append(f'<text x="{x + 18}" y="{y}">{label}</text>')

    def number(x, y, label):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="end">{label}</text>')

    legend(204, 106, "#276096", "Preprocessing and search")
    legend(429, 106, "#87c1ea", "Finalization")
    for x, label in ((745, "Total"), (840, "Trials/fit"), (932, "Rank")):
        number(x, 106, label)
    for i, method in enumerate(METHODS):
        y = 142 + i * 44
        final = summary["mean_seconds"][f"{method}_post_seconds"]
        width = scale * totals[method]
        split = width * (1 - final / summary["mean_seconds"][f"{method}_seconds"])
        svg.append(f'<text x="26" y="{y}" font-weight="600">{LABELS[method]}</text>')
        svg.append(f'<rect x="204" y="{y - 17}" width="{split:.2f}" height="22" fill="#276096"/>')
        svg.append(
            f'<rect x="{204 + split:.2f}" y="{y - 17}" width="{width - split:.2f}" height="22" fill="#87c1ea"/>'
        )
        number(745, y, f"{totals[method]:,.1f}")
        number(840, y, f"{summary['trials'][method]['mean']:.1f}")
        number(932, y, f"{summary['mean_ranks'][method]:.2f}")
    svg.extend(
        [
            '<path d="M26 262H934" stroke="#c6d3e2"/>',
            '<text x="26" y="300" font-size="22" font-weight="700">Paired results by dataset</text>',
            '<text x="26" y="327">Counts refer to the first method. Each task contributes one mean over ten folds and three seeds.</text>',
        ]
    )
    colors = ("#08786f", "#bbc6d4", "#c34f29")
    for j, (color, label) in enumerate(zip(colors, ("Wins", "Ties", "Losses"), strict=True)):
        legend(687 + 89 * j, 365, color, label)
    for i, (a, b) in enumerate(COMPARISONS[:3]):
        y = 399 + i * 44
        counts = summary["task_counts"][f"{a}_vs_{b}"]
        svg.append(f'<text x="26" y="{y}" font-weight="600">{LABELS[a]} vs {LABELS[b]}</text>')
        x = 204.0
        for j, k in enumerate(("wins", "ties", "losses")):
            width = 445 * counts[k] / len(summary["tasks"])
            svg.append(f'<rect x="{x:.2f}" y="{y - 17}" width="{width:.2f}" height="22" fill="{colors[j]}"/>')
            x += width
            number(731 + j * 89, y, counts[k])
    return "\n".join([*svg, "</g>", "</svg>", ""])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/multiseed"))
    folder = parser.parse_args(argv).results
    raw = json.loads((folder / "runs.json").read_text(encoding="utf-8"))
    rows = paired_rows(raw)
    summary = summarize(rows)
    summary["configuration_id"] = raw["configuration_id"]
    _write_json(folder / "summary.json", summary)
    (folder / "TABLES.md").write_text(tables(summary), encoding="utf-8")
    (folder / "overview.svg").write_text(chart(summary), encoding="utf-8")
    with (folder / "paired.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} matched cases, total training spread {summary['spread']:.2%}")


if __name__ == "__main__":
    main()
