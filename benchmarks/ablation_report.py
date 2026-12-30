"""Audit and summarize the fixed-trial initialization and selection ablation."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import fsum
from os.path import relpath
from pathlib import Path
from statistics import mean, median
from urllib.parse import quote

import numpy as np

from benchmarks.summary import TOLERANCE, _direction

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results" / "ablation"
PREFIXES = (0, 3, 15)
SELECTORS = ("azure15", "greedy15", "cap15", "azure40", "greedy40", "cap40")
METRICS = {"roc_auc": "AUC", "log_loss": "Log loss", "rmse": "RMSE"}
TASK_FIELDS = ("panel", "task_id", "name", "metric")
CASE_FIELDS = (*TASK_FIELDS, "fold", "seed", "trials")
SEARCH_FIELDS = (
    "n_trials",
    "n_starts",
    "n_candidates",
    "invalid_trials",
    "duplicate_trials",
    "inner_digest",
    "pool_digest",
    "search_seconds",
    "native_refit_seconds",
    "wall_fit_seconds",
)
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 701
MARGINS = {"roc_auc": (0.001, 0.005), "log_loss": (0.01, 0.05), "rmse": (0.01, 0.05)}

Cell = tuple[int, str]


@dataclass(frozen=True)
class Contrast:
    key: str
    label: str
    weights: dict[Cell, float]
    reference: Cell
    factorial: bool = False


def _pair(key, label, left, right, *, factorial=False):
    return Contrast(key, label, {left: 1, right: -1}, right, factorial)


A, B, C, D = (0, "azure15"), (3, "azure15"), (0, "cap15"), (3, "cap15")
FACTORIAL_CELLS = (A, B, C, D)
PRIMARY = (
    _pair("joint", "Prefix 3 cap15 vs CFO azure15", D, A, factorial=True),
    _pair("portfolio_at_azure", "Prefix 3 vs CFO with azure15", B, A, factorial=True),
    _pair("portfolio_at_cap", "Prefix 3 vs CFO with cap15", D, C, factorial=True),
    _pair("selector_at_cfo", "cap15 vs azure15 with CFO", C, A, factorial=True),
    _pair("selector_at_short", "cap15 vs azure15 with prefix 3", D, B, factorial=True),
    Contrast(
        "portfolio_main", "Portfolio main effect", {A: -0.5, B: 0.5, C: -0.5, D: 0.5}, A, factorial=True
    ),
    Contrast("selector_main", "Selector main effect", {A: -0.5, B: -0.5, C: 0.5, D: 0.5}, A, factorial=True),
    Contrast("interaction", "Difference in differences", {A: 1, B: -1, C: -1, D: 1}, A, factorial=True),
)


def _diagnostics(trials):
    for contrast in PRIMARY:
        if len(contrast.weights) == 2:
            yield Contrast("pair_" + contrast.key, contrast.label, contrast.weights, contrast.reference)
    long = "Portfolio only" if trials == 15 else "Prefix 15"
    yield _pair("long_vs_cfo", f"{long} vs CFO with cap15", (15, "cap15"), C)
    yield _pair("long_vs_short", f"{long} vs prefix 3 with cap15", (15, "cap15"), D)
    yield _pair("short_vs_cfo_single", "Prefix 3 vs CFO with native single", (3, "single"), (0, "single"))
    for prefix, ref, word in ((0, "CFO", "cfo"), (3, "prefix 3", "short")):
        yield _pair(
            f"long_vs_{word}_single",
            f"{long} vs {ref} with native single",
            (15, "single"),
            (prefix, "single"),
        )
    yield _pair(
        "gated_joint", "Prefix 3 gated cap15 vs CFO gated azure15", (3, "cap15_gated"), (0, "azure15_gated")
    )
    for prefix in PREFIXES:
        init = "CFO" if prefix == 0 else f"prefix {prefix}"
        for left, right in (
            ("greedy15", "azure15"),
            ("cap15", "greedy15"),
            ("greedy40", "azure40"),
            ("cap40", "greedy40"),
            ("azure40", "azure15"),
            ("greedy40", "greedy15"),
            ("cap40", "cap15"),
            ("azure15", "single"),
            ("cap15", "single"),
            *((f"{selector}_gated", selector) for selector in SELECTORS),
        ):
            yield _pair(
                f"p{prefix}_{left}_vs_{right}",
                f"{left} vs {right} with {init}",
                (prefix, left),
                (prefix, right),
            )


def pair_rows(rows):
    """Make one row per fold, seed and trial count, preserving all three searches."""
    pairs = {}
    for row in rows:
        key = tuple(row[field] for field in CASE_FIELDS)
        paired = pairs.setdefault(key, dict(zip(CASE_FIELDS, key)))
        tag = f"p{row['prefix']}_"
        paired["split_fingerprint"] = row.get("split_fingerprint")
        paired[tag + "record_sha256"] = row.get("record_sha256")
        paired[tag + "status"] = row["status"]
        if row["status"] != "ok":
            paired[tag + "error"] = row.get("error")
            paired[tag + "wall_fit_seconds"] = row.get("wall_fit_seconds")
            continue
        paired.update({tag + field: row[field] for field in SEARCH_FIELDS})
        base_seconds = row["search_seconds"] + row["native_refit_seconds"]
        paired[tag + "single_score"] = row["single_score"]
        paired[tag + "single_seconds"] = base_seconds
        for selector in SELECTORS:
            result = row["variants"][selector]
            head = tag + selector
            selected_seconds = base_seconds + result["selection_seconds"]
            extra_seconds = result["extra_refit_seconds"]
            paired.update(
                {
                    head + "_score": result["score"],
                    head + "_gated_score": result["gated_score"],
                    head + "_use_vote": result["use_vote"],
                    head + "_members": len(result["members"]),
                    head + "_selection_seconds": result["selection_seconds"],
                    head + "_extra_refit_seconds": extra_seconds,
                    head + "_seconds": selected_seconds + extra_seconds,
                    head + "_gated_seconds": selected_seconds + (extra_seconds if result["use_vote"] else 0),
                }
            )
    return [pairs[key] for key in sorted(pairs)]


def _sign(change, margin):
    return int(change > margin) - int(change < -margin)


def _counts(effects, level):
    counts = Counter(effect[level] for effect in effects)
    return {"wins": counts[1], "ties": counts[0], "losses": counts[-1]}


def _task_effect(rows, scores, contrast):
    metric = rows[0]["metric"]
    reference = scores[contrast.reference]
    denominator = scores[A] if contrast.factorial else reference
    absolute = _direction(metric) * fsum(weight * scores[cell] for cell, weight in contrast.weights.items())
    raw = _sign(absolute, TOLERANCE)
    zero_loss = metric != "roc_auc" and denominator == 0
    if zero_loss:
        change, units = absolute, "absolute_loss"
        practical = conservative = None if contrast.factorial else raw
    else:
        change, units = (
            (absolute, "auc") if metric == "roc_auc" else (absolute / denominator, "relative_loss")
        )
        small, large = MARGINS[metric]
        practical = _sign(change, small + 1e-14)
        conservative = _sign(change, large + 1e-14)
    return {field: rows[0][field] for field in TASK_FIELDS} | {
        "reference_score": reference,
        "loss_denominator": denominator if metric != "roc_auc" else None,
        "candidate_score": next(scores[cell] for cell in contrast.weights if cell != contrast.reference)
        if len(contrast.weights) == 2
        else None,
        "absolute_change": absolute,
        "change": change,
        "units": units,
        "raw": raw,
        "practical": practical,
        "conservative": conservative,
    }


def _complete_effects(rows, contrast):
    blocks = defaultdict(list)
    for row in rows:
        blocks[(row["panel"], row["task_id"])].append(row)

    cells = FACTORIAL_CELLS if contrast.factorial else contrast.weights
    fields = {cell: f"p{cell[0]}_{cell[1]}_score" for cell in cells}
    complete_cases = 0
    effects = []
    for key in sorted(blocks):
        block = blocks[key]
        valid = [row for row in block if all(row.get(field) is not None for field in fields.values())]
        complete_cases += len(valid)
        if len(valid) != len(block):
            continue
        folds = defaultdict(list)
        for row in valid:
            folds[row["fold"]].append(row)
        scores = {
            cell: mean(mean(row[field] for row in fold) for fold in folds.values())
            for cell, field in fields.items()
        }
        effects.append(_task_effect(block, scores, contrast))
    coverage = {
        "expected_tasks": len(blocks),
        "tasks": len(effects),
        "expected_cases": len(rows),
        "cases": complete_cases,
    }
    return effects, coverage


def _bootstrap(effects, level, *, seed, draws):
    strata = defaultdict(list)
    for effect in effects:
        if effect[level] is not None:
            strata[(effect["panel"], effect["metric"])].append(effect[level])
    total = sum(map(len, strata.values()))
    if not total:
        return None
    rng = np.random.default_rng(seed)
    differences = np.zeros(draws)
    for key in sorted(strata):
        values = np.asarray(strata[key])
        samples = rng.integers(len(values), size=(draws, len(values)))
        differences += values[samples].sum(axis=1)
    return np.percentile(differences / total, [2.5, 97.5]).tolist()


def _impact(effects):
    result = {level: _counts(effects, level) for level in ("raw", "practical", "conservative")}
    practical = result["practical"]
    total = sum(practical.values())
    result["net_practical"] = (practical["wins"] - practical["losses"]) / total if total else None
    return result


def _by_metric(effects, metric):
    tasks = [effect for effect in effects if effect["metric"] == metric]
    changes = [effect["change"] for effect in tasks if effect["units"] != "absolute_loss"]
    return _impact(tasks) | {
        "tasks": len(tasks),
        "zero_loss_references": len(tasks) - len(changes),
        "mean_change": mean(changes) if changes else None,
        "median_change": median(changes) if changes else None,
    }


def _summarize_contrast(rows, contrast, *, primary, seed, draws):
    effects, coverage = _complete_effects(rows, contrast)
    result = _impact(effects) | {
        "label": contrast.label,
        "coverage": coverage,
        "by_metric": {metric: _by_metric(effects, metric) for metric in METRICS},
        "task_results": effects,
    }
    if primary:
        by_seed = {}
        for run_seed in sorted({row["seed"] for row in rows}):
            tasks, coverage = _complete_effects([row for row in rows if row["seed"] == run_seed], contrast)
            by_seed[str(run_seed)] = _impact(tasks) | {"coverage": coverage}
        result.update(
            bootstrap_95=_bootstrap(effects, "practical", seed=seed, draws=draws),
            conservative_bootstrap_95=_bootstrap(effects, "conservative", seed=seed, draws=draws),
            by_seed=by_seed,
        )
    return result


def _timing(rows):
    fields = (
        "search_seconds",
        "native_refit_seconds",
        "wall_fit_seconds",
        "single_seconds",
        *(
            f"{selector}{suffix}"
            for selector in SELECTORS
            for suffix in ("_selection_seconds", "_extra_refit_seconds", "_seconds", "_gated_seconds")
        ),
    )
    output = {}
    for prefix in PREFIXES:
        tag = f"p{prefix}_"
        valid = [row for row in rows if row[tag + "status"] == "ok"]
        group = {
            "searches": len(valid),
            "expected_searches": len(rows),
            "greedy15_over_three": sum(row[tag + "greedy15_members"] > 3 for row in valid),
            "cap15_gate_native": sum(not row[tag + "cap15_use_vote"] for row in valid),
        }
        for field in fields:
            values = [row[tag + field] for row in valid]
            group[field] = (
                {"median": median(values), "p90": float(np.percentile(values, 90)), "total": sum(values)}
                if values
                else None
            )
        output[str(prefix)] = group
    return output


def _seed_replay(rows):
    """Count repeated validation inputs across seeds without inflating the task count."""
    seeds = {row["seed"] for row in rows}
    output = {}
    for prefix in PREFIXES:
        tag = f"p{prefix}_"
        groups = defaultdict(list)
        valid = [row for row in rows if row[tag + "status"] == "ok"]
        for row in valid:
            groups[row["panel"], row["task_id"], row["fold"]].append(row)
        complete = [
            group for group in groups.values() if len(seeds) > 1 and {r["seed"] for r in group} == seeds
        ]
        output[str(prefix)] = {
            "complete_folds": len(complete),
            "identical_holdouts": sum(
                len({r[tag + "inner_digest"] for r in group}) == 1 for group in complete
            ),
            "identical_pools": sum(len({r[tag + "pool_digest"] for r in group}) == 1 for group in complete),
            "duplicate_trials": sum(row[tag + "duplicate_trials"] for row in valid),
            "invalid_trials": sum(row[tag + "invalid_trials"] for row in valid),
        }
    return output


def summarize_pairs(pairs, *, seed=BOOTSTRAP_SEED, draws=BOOTSTRAP_DRAWS):
    """Summarize complete task effects and retain both paired and factorial estimates."""
    panels = sorted({row["panel"] for row in pairs}, key=lambda panel: (panel != "original", panel))
    tasks = sorted({tuple(row[field] for field in TASK_FIELDS) for row in pairs})
    summary = {
        "bootstrap": {"seed": seed, "draws": draws, "strata": ["panel", "metric"]},
        "raw_tolerance": TOLERANCE,
        "margins": MARGINS,
        "paired_cases": len(pairs),
        "expected_searches": len(pairs) * len(PREFIXES),
        "tasks": [dict(zip(TASK_FIELDS, task)) for task in tasks],
        "failures": [
            {field: row[field] for field in CASE_FIELDS}
            | {"prefix": prefix, "error": row.get(f"p{prefix}_error")}
            for row in pairs
            for prefix in PREFIXES
            if row[f"p{prefix}_status"] != "ok"
        ],
        "trials": {},
    }
    for trials in sorted({row["trials"] for row in pairs}):
        trial_rows = [row for row in pairs if row["trials"] == trials]
        budget = summary["trials"][str(trials)] = {}
        for panel in ["all", *panels]:
            rows = trial_rows if panel == "all" else [row for row in trial_rows if row["panel"] == panel]
            budget[panel] = {
                "contrasts": {
                    contrast.key: _summarize_contrast(rows, contrast, primary=True, seed=seed, draws=draws)
                    for contrast in PRIMARY
                },
                "diagnostics": {
                    contrast.key: _summarize_contrast(rows, contrast, primary=False, seed=seed, draws=draws)
                    for contrast in _diagnostics(trials)
                },
                "timing": _timing(rows),
                "seed_replay": _seed_replay(rows),
            }
    return summary


def _wtl(counts):
    return "/".join(str(counts[key]) for key in ("wins", "ties", "losses"))


def _percent(value):
    if value is None:
        return "—"
    return f"{value:+.1%}" if value else "0.0%"


def _interval(interval):
    return f"[{_percent(interval[0])}, {_percent(interval[1])}]" if interval is not None else "—"


def _change(value, units):
    if value is None:
        return "—"
    if units == "relative_loss":
        return f"{value:+.3%}" if value else "0.000%"
    return f"{value:+.6g}" + (" abs." if units == "absolute_loss" else "")


def _text(value):
    return str(value).replace("|", r"\|").replace("\n", " ")


def _table(header, rows):
    def line(columns):
        return "| " + " | ".join(map(str, columns)) + " |\n"

    return line(header) + line(["---"] * len(header)) + "".join(line(row) for row in rows) + "\n"


def _coverage(coverage):
    return f"{coverage['tasks']}/{coverage['expected_tasks']}"


def _primary_table(groups):
    return _table(
        (
            "Panel",
            "Contrast",
            "Tasks",
            "Raw W/T/L",
            "Practical W/T/L",
            "Net and 95% interval",
            "Larger W/T/L",
            "Larger 95% interval",
        ),
        (
            (
                panel,
                result["label"],
                _coverage(result["coverage"]),
                _wtl(result["raw"]),
                _wtl(result["practical"]),
                f"{_percent(result['net_practical'])} {_interval(result['bootstrap_95'])}",
                _wtl(result["conservative"]),
                _interval(result["conservative_bootstrap_95"]),
            )
            for panel, group in groups.items()
            for result in group["contrasts"].values()
        ),
    )


def _metric_table(group):
    return _table(
        ("Metric", "Contrast", "Mean change", "Median change", "Practical W/T/L", "Zero loss references"),
        (
            (
                METRICS[metric],
                result["label"],
                _change(stats["mean_change"], units),
                _change(stats["median_change"], units),
                _wtl(stats["practical"]),
                stats["zero_loss_references"],
            )
            for metric in METRICS
            for units in ["auc" if metric == "roc_auc" else "relative_loss"]
            for result in group["contrasts"].values()
            for stats in [result["by_metric"][metric]]
            if stats["tasks"]
        ),
    )


def _seed_table(groups):
    return _table(
        (
            "Panel",
            "Seed",
            "Overall",
            "Portfolio at Azure",
            "Portfolio at cap",
            "Selector at CFO",
            "Selector at prefix 3",
            "Portfolio main",
            "Selector main",
            "Interaction",
        ),
        (
            (
                panel,
                run_seed,
                *(_wtl(result["by_seed"][run_seed]["practical"]) for result in contrasts.values()),
            )
            for panel, group in groups.items()
            for contrasts in [group["contrasts"]]
            for run_seed in contrasts["joint"]["by_seed"]
        ),
    )


def _diagnostic_table(groups):
    return _table(
        (
            "Contrast",
            "Tasks overall",
            "Raw W/T/L overall",
            "Larger W/T/L overall",
            *(f"Practical W/T/L {panel}" for panel in groups),
        ),
        (
            (
                result["label"],
                _coverage(result["coverage"]),
                _wtl(result["raw"]),
                _wtl(result["conservative"]),
                *(_wtl(group["diagnostics"][key]["practical"]) for group in groups.values()),
            )
            for key, result in groups["all"]["diagnostics"].items()
        ),
    )


def _timing_table(groups):
    def seconds(stats):
        return f"{stats['median']:.3f} / {stats['p90']:.3f}" if stats else "—"

    return _table(
        (
            "Panel",
            "Prefix",
            "Searches",
            "Search only",
            "Native single",
            "Azure15",
            "Cap15",
            "Replay wall time",
            "Greedy15 uses >3 members",
            "Cap15 gate keeps single",
        ),
        (
            (
                panel,
                prefix,
                f"{timing['searches']}/{timing['expected_searches']}",
                *(
                    seconds(timing[field])
                    for field in (
                        "search_seconds",
                        "single_seconds",
                        "azure15_seconds",
                        "cap15_seconds",
                        "wall_fit_seconds",
                    )
                ),
                timing["greedy15_over_three"],
                timing["cap15_gate_native"],
            )
            for panel, group in groups.items()
            for prefix, timing in group["timing"].items()
        ),
    )


def _overview(summary):
    rows = []
    for trials, groups in summary["trials"].items():
        group = groups["all"]
        counts = group["contrasts"]
        timing = group["timing"]
        baseline = timing["0"]["search_seconds"]
        warm = timing["3"]["search_seconds"]
        ratio = "—"
        if (
            baseline
            and warm
            and baseline["total"] > 0
            and all(timing[p]["searches"] == timing[p]["expected_searches"] for p in ("0", "3"))
        ):
            ratio = f"{warm['total'] / baseline['total']:.2f}×"
        rows.append(
            (
                trials,
                *(
                    _wtl(counts[k]["practical"])
                    for k in ("portfolio_main", "selector_main", "joint", "interaction")
                ),
                ratio,
            )
        )
    return (
        "## Results at a glance\n\n"
        "The first two columns of effects isolate three learned starts and the capped greedy selector. "
        "Each averages over both settings of the other factor. Counts are practical wins/ties/losses. "
        "For interaction they count positive, negligible and negative differences. "
        "The search time ratio compares total search seconds for prefix 3 with CFO, before replay and refits.\n\n"
        + _table(("Trials", "Portfolio", "Selector", "Combined", "Interaction", "Search time ratio"), rows)
    )


def render(summary, *, output):
    protocol = quote(relpath(ROOT / "benchmarks" / "ABLATION_PROTOCOL.md", output))
    source = summary["source"]
    study = (
        "This smoke run uses synthetic fixtures. "
        if all(task["panel"] == "synthetic" for task in summary["tasks"])
        else "This ablation reuses the 29 OpenML tasks from the matched-time study to explain its results. "
    )
    text = (
        "# Fixed-trial FLAML ablation\n\n"
        f"{study}Each trial budget uses fresh searches. CFO handles all trials in prefix 0, "
        "follows three learned starts in prefix 3, and follows 15 learned starts in prefix 15 if trials remain. "
        f"The two budgets are analyzed independently. [Protocol]({protocol})\n\n"
        f"{_overview(summary)}"
        "## Reading the comparisons\n\n"
        "All six selectors replay the same validation predictions for each search. They share a pool with one "
        "candidate per learner and effective configuration. The earlier matched-time Azure-style vote could "
        "keep repeated configurations. Azure uses the local Azure-style first group and tie policy. Greedy "
        "uses a single starting model, and cap uses the same greedy rule with at most three distinct members. "
        "The 15 and 40 suffixes are the numbers of selection positions with replacement. Raw voting uses "
        "the selected prefix of that trajectory. The validation gate uses the native single winner when a vote "
        "fails to improve its inner score within the protocol's tolerance.\n\n"
        f"The audit verified {summary['paired_cases']:,} paired fold–seed–budget cases and "
        f"{summary['expected_searches']:,} searches, including {len(summary['failures']):,} failed searches. "
        "Each factorial contrast uses tasks with complete scores for all four arms at every fold and seed. "
        "Standalone pairwise contrasts require complete scores for both arms. "
        f"[Audited input]({source['path']}) · [Paired cases](paired.csv) · "
        "[Task-level effects](TASKS.md) · [Numeric summary](summary.json)\n\n"
        "Task scores average seeds within each fold, then average the folds. A positive simple effect indicates "
        "higher AUC or lower loss. All eight primary contrasts share a scale within a task. They use absolute "
        "AUC differences or loss reductions divided by the CFO azure15 loss. The two main effects average "
        "their corresponding conditional effects. The interaction subtracts the portfolio effect under "
        "azure15 from the effect under cap15. A positive interaction means the portfolio helps more under "
        "cap15. The main effects sum to the overall change. Standalone pairwise diagnostics divide loss "
        "reductions by the named reference arm's loss.\n\n"
        "Raw counts use a score tolerance of 1e-10. Practical counts use 0.001 absolute AUC and 1% relative loss. "
        "Larger margins use 0.005 and 5%. At zero reference loss, pairwise counts treat a positive loss beyond "
        "numerical tolerance as deterioration. Factorial effects retain absolute changes when "
        "their common loss baseline is zero. Those tasks contribute to raw counts. The relative summaries, "
        "practical counts and bootstrap intervals use tasks whose effects are defined on the threshold scale.\n\n"
        "The net practical win proportion is wins minus losses divided by the number of classified tasks. "
        f"Intervals show the 2.5th and 97.5th percentiles over {summary['bootstrap']['draws']:,} draws that "
        f"resample whole tasks within panel and metric using seed {summary['bootstrap']['seed']}. "
        "The later panel has nine tasks and can yield wide intervals.\n\n"
    )
    for trials, groups in summary["trials"].items():
        text += f"## {trials} completed trials\n\n" + _primary_table(groups)
        text += "### Effects by metric across panels\n\n" + _metric_table(groups["all"])
        text += "### Practical counts by seed\n\n" + _seed_table(groups)
        replay = groups["all"]["seed_replay"]
        if any(group["complete_folds"] for group in replay.values()):
            text += (
                "### Repeated inputs across search seeds\n\n"
                "Each fold counts once when all seeds succeeded. Identical pools have exactly the same ordered "
                "candidate identifiers, validation losses and prediction bytes. At 15 trials the longest "
                "prefix leaves no adaptive proposals. The last two columns count individual trials across all "
                "successful searches. Repeated effective configurations are removed before selection.\n\n"
            )
            text += _table(
                (
                    "Prefix",
                    "Complete folds",
                    "Identical holdouts",
                    "Identical pools",
                    "Duplicate trials",
                    "Invalid trials",
                ),
                (
                    (
                        prefix,
                        group["complete_folds"],
                        group["identical_holdouts"],
                        group["identical_pools"],
                        group["duplicate_trials"],
                        group["invalid_trials"],
                    )
                    for prefix, group in replay.items()
                ),
            )
        text += "### Secondary pairwise contrasts\n\n" + _diagnostic_table(groups)
        text += "### Fit-time and selection diagnostics\n\n" + _timing_table(groups)
    text += (
        "Timing cells show median and 90th percentile seconds. The final two columns count successful searches. "
        "Each attributed selector time includes the "
        "shared search and native refit, its replay and the additional full-data refits of the members it uses. "
        "A gated vote that retains the single model receives the replay charge and the native cost. The replay "
        "wall time covers all six selectors and the shared refits. Replay evaluates selectors in the fixed order "
        + ", ".join(SELECTORS)
        + " and shares a validation score cache keyed by SHA-256 digests of the predictions. "
        "These pooled replay timings describe accounted work. Relative wall-time performance would require "
        "independent full runs.\n\n"
        "The archive reproduces these tables from the saved scores and retains candidate counts, configuration "
        "identifiers and prediction hashes. Repeating the six selection algorithms on newly captured predictions "
        "requires another training run.\n"
    )
    if summary.get("validation_auc_roundoff"):
        text += (
            f"\nThe archive preserves {summary['validation_auc_roundoff']} validation AUC scores "
            "of 1.0000000000000002. The audit accepts one floating-point step above one for the internal "
            "integration result. Outer scores still require AUC in [0, 1]. No stored score was clipped.\n"
        )
    if summary["failures"]:
        text += "\n## Failed searches\n\n" + _table(
            ("Panel", "Task", "Fold", "Seed", "Trials", "Prefix", "Error"),
            (
                (
                    row["panel"],
                    row["task_id"],
                    row["fold"],
                    row["seed"],
                    row["trials"],
                    row["prefix"],
                    _text(row["error"]),
                )
                for row in summary["failures"]
            ),
        )
    return text


def render_tasks(summary):
    text = (
        "# Task-level FLAML ablation effects\n\n"
        "Values are absolute AUC changes or relative loss reductions. When reference loss is zero, the number "
        "marked abs. is an absolute loss reduction. A dash indicates missing coverage for that contrast. "
        "The eight factorial effects use CFO with azure15 as their common "
        "loss denominator. [Report](REPORT.md) · [Numeric summary](summary.json)\n\n"
    )
    for trials, groups in summary["trials"].items():
        tasks = {tuple(task[field] for field in TASK_FIELDS): {} for task in summary["tasks"]}
        for contrast, result in groups["all"]["contrasts"].items():
            for row in result["task_results"]:
                tasks[(row["panel"], row["task_id"], row["name"], row["metric"])][contrast] = row
        text += f"## {trials} completed trials\n\n"
        text += (
            "### Mean outer scores\n\nHigher AUC and lower losses are better. Each column identifies "
            "the starting prefix and the selector. The last column is a secondary comparison.\n\n"
        )
        long_scores = {
            r["task_id"]: r["candidate_score"]
            for r in groups["all"]["diagnostics"]["long_vs_short"]["task_results"]
        }
        scores = []
        for (panel, task_id, name, metric), effects in sorted(tasks.items()):
            values = (
                effects.get("joint", {}).get("reference_score"),
                effects.get("portfolio_at_azure", {}).get("candidate_score"),
                effects.get("selector_at_cfo", {}).get("candidate_score"),
                effects.get("joint", {}).get("candidate_score"),
                long_scores.get(task_id),
            )
            scores.append(
                (
                    panel,
                    _text(name),
                    METRICS[metric],
                    *("—" if value is None else f"{value:.6f}" for value in values),
                )
            )
        text += _table(
            ("Panel", "Task", "Metric", "CFO azure15", "3 azure15", "CFO cap15", "3 cap15", "15 cap15"),
            scores,
        )
        text += "### Paired effects\n\n" + _table(
            (
                "Panel",
                "Task ID",
                "Task",
                "Metric",
                "Overall",
                "Portfolio at Azure",
                "Portfolio at cap",
                "Selector at CFO",
                "Selector at prefix 3",
                "Portfolio main",
                "Selector main",
                "Interaction",
            ),
            (
                (
                    panel,
                    task_id,
                    _text(name),
                    METRICS[metric],
                    *(
                        _change(effects[contrast.key]["change"], effects[contrast.key]["units"])
                        if contrast.key in effects
                        else "—"
                        for contrast in PRIMARY
                    ),
                )
                for (panel, task_id, name, metric), effects in sorted(tasks.items())
            ),
        )
    return text.rstrip() + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_OUTPUT / "runs.json.gz")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    from benchmarks.ablation_audit import audit_run

    with gzip.open(args.input, "rt", encoding="utf-8") as handle:
        raw = json.load(handle)
    audit_run(raw)
    pairs = pair_rows(raw["rows"])
    summary = summarize_pairs(pairs)
    summary["validation_auc_roundoff"] = sum(
        variant.get("validation", 0) > 1
        for row in raw["rows"]
        if row["metric"] == "roc_auc"
        for variant in row.get("variants", {}).values()
    )
    summary["source"] = {
        "configuration_id": raw["configuration_id"],
        "path": quote(relpath(args.input, args.output)),
        "sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    columns = [*CASE_FIELDS, *sorted({key for row in pairs for key in row}.difference(CASE_FIELDS))]
    with (args.output / "paired.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(pairs)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (args.output / "REPORT.md").write_text(render(summary, output=args.output), encoding="utf-8")
    (args.output / "TASKS.md").write_text(render_tasks(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
