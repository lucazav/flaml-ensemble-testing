"""Audit matched resources and summarize by task without pooling metric units."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

from . import independent_audit, independent_fit, timed
from .portfolio_report import _bootstrap, _counts, _delta, _table, _wtl
from .summary import _direction

MAIN = list("ABCDEFGHI")
CONTRASTS = [
    ("C", "A", "all"),
    ("C", "B", "all"),
    ("E", "C", "classification"),
    ("F", "E", "regression"),
    ("H", "C", "all"),
    ("G", "D", "all"),
    ("I", "H", "all"),
]
OTHER = [
    (l, r, "all")
    for l, r in (
        ("H", "A"),
        ("E", "C"),
        ("F", "C"),
        ("F", "E"),
        ("D", "C"),
        ("E", "D"),
        ("B", "A"),
        ("I", "A"),
        ("J", "H"),
        ("U", "H"),
    )
]


def holm(values):
    order = np.argsort(values)
    corrected = np.empty(len(order))
    adjusted = 0.0
    for i, index in enumerate(order):
        adjusted = max(adjusted, values[index] * (len(order) - i))
        corrected[index] = min(1.0, adjusted)
    return corrected.tolist()


def rule(raw):
    selected = raw.arm.eq(np.where(raw.metric == "rmse", "F", "E"))
    return raw[selected].assign(arm="H")


def full_budget(raw, choices):
    """Keep the original final-model budget and expose all first-use costs."""
    plan = pd.DataFrame(
        [
            {
                "key": key,
                "fold": fold,
                "arm": independent_fit.BY_NAME[choice["choice"]],
                "debit": choice["seconds"],
                "stage": choice["trials"],
            }
            for key, block in choices.items()
            for fold, choice in enumerate(block)
            if choice["status"] == "ok"
        ]
    )
    selected = raw.merge(plan, on=["key", "fold", "arm"], validate="many_to_one")
    return selected.assign(
        arm="U",
        seconds=selected.seconds + selected.debit,
        trials=selected.trials + selected.stage,
        pilot_seconds=selected.debit,
        pilot_trials=selected.stage,
    )


def aggregate(raw):
    """Produce one mean per dataset, only for complete grids of results."""
    obs = raw.copy()
    obs["ok"] = obs.status == "ok"
    obs["failed"] = obs.status == "failed"
    obs["infeasible"] = obs.status == "infeasible"
    obs["sensitivity"] = obs.score.where(~obs.failed, obs.prior_score)
    fields = {
        "attempts": ("fold", "size"),
        "ok": ("ok", "sum"),
        "failed": ("failed", "sum"),
        "infeasible": ("infeasible", "sum"),
        "seconds": ("seconds", "sum"),
        "trials": ("trials", "median"),
    }
    for field in (
        "search_seconds",
        "selection_seconds",
        "post_seconds",
        "pilot_seconds",
        "model_seconds",
        "extra_refit_seconds",
        "native_refit_seconds",
    ):
        if field in obs:
            fields[field] = (field, "sum")
    for field in ("ms_1", "ms_100", "ms_1000", "members", "model_bytes", "peak_rss", "model_trials"):
        if field in obs:
            fields[field] = (field, "median")
    keys = ["key", "name", "metric", "arm"]
    tasks = obs.groupby(keys).agg(**fields)
    scores = ["score", "sensitivity"]
    folds = obs.groupby(keys + ["fold"])[scores].mean()
    tasks[scores] = folds.groupby(keys).mean()
    for seed in timed.SEEDS:
        tasks[f"seed_{seed}"] = obs[obs.seed == seed].groupby(keys).score.mean()
    tasks.loc[tasks.ok != 30, ["score", *(f"seed_{s}" for s in timed.SEEDS)]] = np.nan
    tasks.loc[(tasks.attempts != 30) | (tasks.infeasible > 0), "sensitivity"] = np.nan
    return tasks.reset_index()


def _counts_for(pairs, col="score", sign="practical_sign"):
    return _wtl(_counts(_delta(r["metric"], r[col + "_x"], r[col + "_y"])[sign] for r in pairs))


def compare(tasks, left, right, *, timed, scope="all", infer=True):
    if scope == "classification":
        tasks = tasks[tasks.metric != "rmse"]
    if scope == "regression":
        tasks = tasks[tasks.metric == "rmse"]
    if scope in ("roc_auc", "log_loss", "rmse"):
        tasks = tasks[tasks.metric == scope]
    joined = tasks[tasks.arm == left].merge(tasks[tasks.arm == right], on=["key", "metric"], validate="1:1")
    sensitivity = joined.dropna(subset=["sensitivity_x", "sensitivity_y"]).to_dict("records")
    pairs = joined.dropna(subset=["score_x", "score_y"]).to_dict("records")

    def spread(p):
        a, b = sum(r["seconds_x"] for r in p), sum(r["seconds_y"] for r in p)
        return max(a, b) / min(a, b) - 1 if min(a, b) > 0 else None

    short = [] if "U" in (left, right) else [r for r in pairs if not timed or spread([r]) <= 0.05]
    complete = len(pairs) == tasks.key.nunique() and "U" not in (left, right)
    matched = bool(pairs) and complete and len(short) == len(pairs) and (not timed or spread(pairs) <= 0.02)
    result = {
        "left": left,
        "right": right,
        "scope": scope,
        "tasks": len(pairs),
        "planned": tasks.key.nunique(),
        "wtl": _counts_for(pairs),
        "large": _counts_for(pairs, sign="conservative_sign"),
        "sensitivity_wtl": _counts_for(sensitivity, "sensitivity"),
        "matched_tasks": len(short),
        "matched_wtl": _counts_for(short),
        "matched": matched,
        "spread": spread(pairs),
        "subset_spread": spread(short),
        "seeds": [_counts_for(pairs, f"seed_{s}") for s in (42, 137, 2026)],
    }
    if not infer:
        return result
    groups = []
    effects = []
    for metric in ("roc_auc", "log_loss", "rmse"):
        stratum = []
        for row in pairs:
            if row["metric"] != metric:
                continue
            delta = _delta(metric, row["score_x"], row["score_y"])
            stratum.append({"comparison": delta})
            if metric == "roc_auc":
                effects.append(delta["auc_difference"] / 0.001)
            elif delta["relative_loss_reduction"] is not None:
                effects.append(delta["relative_loss_reduction"] / 0.01)
        groups.append(stratum)
    p = float(wilcoxon(effects, alternative="two-sided").pvalue) if any(effects) else 1.0
    return result | {
        "ci": _bootstrap(groups, "practical_sign", seed=701, draws=10000),
        "p": p,
        "test_n": len(effects),
    }


def ranks(tasks):
    """Rank the nine procedures only where all nine scores exist."""
    matrix = (
        tasks.pivot(index=["key", "metric"], columns="arm", values="score").reindex(columns=MAIN).dropna()
    )
    signed = matrix.mul([_direction(k) for _, k in matrix.index], axis=0)
    ranking = signed.rank(axis=1, ascending=False, method="average")
    result = {
        "complete": len(ranking),
        "mean": ranking.mean().to_dict() if len(ranking) else {},
        "friedman_p": None,
    }
    if len(ranking) >= 2 and (ranking.nunique(axis=1) > 1).any():
        result["friedman_p"] = float(friedmanchisquare(*ranking.to_numpy().T).pvalue)
    return result


def summarize(tasks, level):
    is_time = level.startswith("t")
    main = [compare(tasks, l, r, timed=is_time, scope=scope) for l, r, scope in CONTRASTS]
    if level == "t2":
        adjusted = holm([r["p"] for r in main])
        for r, p in zip(main, adjusted, strict=True):
            r["p_holm"] = p
            r["supported"] = bool(r["matched"] and r["test_n"] == r["tasks"] and r["ci"][0] > 0 and p < 0.05)
    extras = OTHER + [(m + "_auto", m, "all") for m in "CDEF"]
    diagnostics = [
        compare(tasks, l, r, timed=is_time, scope=scope, infer=False)
        for l, r, scope in extras
        if l in tasks.arm.values
    ]
    by_metric = [
        compare(tasks, l, r, timed=is_time, scope=m, infer=False)
        for l, r in [("C", "A"), ("E", "C"), ("F", "E"), ("H", "C"), ("H", "A"), ("I", "H")]
        for m in ["roc_auc", "log_loss", "rmse"]
    ]
    return {"ranks": ranks(tasks), "primary": main, "other": diagnostics, "metrics": by_metric}


def allowance_checks(raw):
    results = {}
    for arm, group in raw.groupby("arm"):
        valid = group[group.status == "ok"]
        delta = valid.seconds - valid.target
        floor = valid.model_trials == 6
        by_task = group.groupby("key")[["seconds", "nominal"]].sum()
        results[arm] = {
            "floor": int(floor.sum()),
            "ceiling": int((valid.model_trials == 300).sum()),
            "floor_over": int((floor & (delta > 0)).sum()),
            "over": int((delta > 0).sum()),
            "under": int((delta < 0).sum()),
            "over_seconds": float(delta.clip(lower=0).sum()),
            "floor_over_seconds": float(delta[floor].clip(lower=0).sum()),
            "outside_5pct": int(((by_task.seconds / by_task.nominal - 1).abs() > 0.05).sum()),
        }
    return results


def _paired(tasks, left, right, qualify=False):
    pair = (
        tasks[tasks.arm == left]
        .merge(tasks[tasks.arm == right], on=["key", "metric"], validate="1:1")
        .dropna(subset=["score_x", "score_y"])
    )
    if qualify:
        ratio = pair.seconds_x / pair.seconds_y
        pair = pair[ratio.between(1 / 1.05, 1.05)]
    return pair


def tie_cost(tasks):
    paired = _paired(tasks, "G", "D")
    ties = [
        r
        for r in paired.to_dict("records")
        if _delta(r["metric"], r["score_x"], r["score_y"])["practical_sign"] == 0
    ]
    return {"tasks": len(ties)} | {
        col: float(np.median([r[col + "_x"] / r[col + "_y"] for r in ties])) if ties else None
        for col in ("seconds", "ms_1", "ms_100", "ms_1000", "model_bytes")
    }


def budget_change(short, long, *, qualify=False):
    pairs = [_paired(t, "H", "C", qualify) for t in (short, long)]
    keys = set(pairs[0].key) & set(pairs[1].key)
    return {"tasks": len(keys)} | {
        level: _counts_for(p[p.key.isin(keys)].to_dict("records"))
        for level, p in zip(("t2", "t8"), pairs, strict=True)
    }


def analysis(directory, level, context):
    raw = independent_audit.read_level(directory, level, context)
    selected = full_budget(raw, context[2])
    diagnostics = raw[raw.arm.isin(list("CDEF"))]
    auto = diagnostics.assign(arm=diagnostics.arm + "_auto", score=diagnostics.auto_score)
    tasks = aggregate(pd.concat([raw, rule(raw), selected, auto], ignore_index=True))
    entry = summarize(tasks, level)
    entry["hybrid_cost_on_ties"] = tie_cost(tasks)
    entry["status"] = raw.status.value_counts().to_dict()
    entry["actual_model_seconds"] = float(raw.model_seconds.sum())
    entry["actual_model_trials"] = int(raw.model_trials.sum())
    entry["charges"] = {}
    for arm in [*MAIN, "J", "U"]:
        group = tasks[tasks.arm == arm]
        if group.empty:
            continue
        r = {
            "tasks": int(group.score.notna().sum()),
            "seconds": group.seconds.sum(),
            "failed": int(group.failed.sum()),
            "infeasible": int(group.infeasible.sum()),
        }
        for col in (
            "trials",
            "model_trials",
            "members",
            "model_bytes",
            "peak_rss",
            "ms_1",
            "ms_100",
            "ms_1000",
        ):
            values = group.loc[group.score.notna(), col].dropna()
            r[col] = float(values.median()) if len(values) else None
        entry["charges"][arm] = r
    if level[0] == "t":
        entry["allowance_checks"] = allowance_checks(pd.concat([raw, rule(raw)], ignore_index=True))
        entry["ceilings"] = raw[raw.model_trials == 300].arm.value_counts().to_dict()
        entry["floors"] = raw[raw.model_trials == 6].arm.value_counts().to_dict()
    entry["cost_projection"] = {}
    for uses in (1, 5, 10, 25, 36, 50):
        valid = selected[selected.status == "ok"]
        entry["cost_projection"][str(uses)] = {
            "cases": len(valid),
            "seconds_per_fit": float((valid.model_seconds + valid.debit / uses).mean()),
            "trials_per_fit": float((valid.model_trials + valid.stage / uses).mean()),
        }
    wide = tasks[tasks.arm.isin(MAIN)].pivot(index="key", columns="arm", values="seconds")
    complete = tasks[tasks.arm.isin(MAIN)].groupby("key").ok.min() == 30
    spread = wide.max(axis=1) / wide.min(axis=1) - 1
    selected_keys = complete & (spread.le(0.05) if level.startswith("t") else True)
    entry["qualified_ranks"] = ranks(tasks[tasks.key.isin(selected_keys[selected_keys].index)])
    panel = wide.loc[selected_keys].sum()
    entry["qualified_spread"] = float(panel.max() / panel.min() - 1) if panel.min() > 0 else None
    return entry, tasks.assign(level=level)


def _fmt(number, digits=2):
    return "—" if number is None else f"{number:.{digits}f}"


def _pct(number):
    return "—" if number is None else f"{number:.2%}"


def _label(level):
    return level[1:] + ("×" if level.startswith("t") else " trials")


def tables(entries):
    lines = [
        "# Nine FLAML procedures on the independent panel",
        "",
        (
            "See the [design](../../benchmarks/INDEPENDENT_PROTOCOL.md), [sources](SOURCES.md), "
            "[per-task scores](tasks.csv) and [full statistics](summary.json)."
        ),
        "",
        (
            "A is the independent single winner and B is native stacking. C through F all use the original "
            "Caruana vote, starting from standard CFO, original v1, cost-v1 and cost-six respectively. "
            "G is the capped hybrid. H uses E for classification and F for regression. I debits one "
            "advisor decision over 36 uses. J charges it in full before search. U keeps the chosen "
            "model's full allowance and adds the decision cost as a diagnostic."
        ),
        "",
        (
            "A win requires more than 0.001 AUC or 1% relative loss reduction. Larger margins are "
            "0.005 and 5%. W/T/L counts wins, ties and losses for the first method. Scores average "
            "seeds within each fold and then folds within each dataset. Every dataset contributes once. "
            "Lower mean ranks are better. The first table uses datasets with complete scores for A–I."
        ),
        "",
        "## Overall ranks",
        "",
    ]
    lines += _table(
        ["Allowance", "Tasks", *MAIN, "Friedman p"],
        [
            [
                _label(level),
                e["ranks"]["complete"],
                *[_fmt(e["ranks"]["mean"].get(m)) for m in MAIN],
                "—" if e["ranks"]["friedman_p"] is None else f"{e['ranks']['friedman_p']:.3g}",
            ]
            for level, e in entries.items()
        ],
    )
    lines += [
        "### Time-matched ranks",
        "",
        (
            "The subset requires complete A–I scores and at most 5% spread in summed training time "
            "on each task. Check the separate 2% pooled target in the final column."
        ),
        "",
    ]
    lines += _table(
        ["Allowance", "Tasks", *MAIN, "Pooled spread"],
        [
            [
                _label(level),
                e["qualified_ranks"]["complete"],
                *[_fmt(e["qualified_ranks"]["mean"].get(m)) for m in MAIN],
                _pct(e["qualified_spread"]),
            ]
            for level, e in entries.items()
            if level[0] == "t"
        ],
    )
    if "t2" in entries:
        lines += [
            "## Prespecified tests at 2×",
            "",
            (
                "Intervals resample whole tasks within metric 10,000 times and cover the fraction of wins "
                "minus losses. The two-sided Wilcoxon tests use paired changes in practical-margin units. "
                "The Holm adjustment covers seven contrasts. A positive conclusion requires complete timing "
                "matches, a strictly positive lower confidence bound and adjusted p below 0.05."
            ),
            "",
        ]
        rows = []
        for r in entries["t2"]["primary"]:
            rows.append(
                [
                    r["left"] + " vs " + r["right"],
                    r["scope"],
                    r["wtl"],
                    r["matched_wtl"],
                    " to ".join(map(_pct, r["ci"])) if r["ci"] else "—",
                    f"{r['p_holm']:.4g}",
                    "Yes" if r["matched"] else "No",
                    "Yes" if r["supported"] else "No",
                ]
            )
        lines += _table(
            ["Contrast", "Tasks", "All W/T/L", "Within 5%", "95% CI", "Holm p", "Time match", "Supported"],
            rows,
        )
    for level, e in entries.items():
        lines += [
            "## " + _label(level),
            "",
            (
                "Training seconds are sums across all attempts per method. Resource columns are medians "
                "of within-task medians on completed tasks. Prediction times use warm calls in milliseconds. "
                "The two trial columns include and exclude the advisor debit, respectively. H and U reuse "
                "existing observations. J may exhaust the budget during selection. Size covers the "
                "serialized estimator core and excludes the outer AutoML preprocessing wrapper."
            ),
            "",
        ]
        rows = []
        for arm, r in e["charges"].items():
            rows.append(
                [
                    arm,
                    r["tasks"],
                    r["failed"],
                    r["infeasible"],
                    _fmt(r["seconds"]),
                    _fmt(r["trials"], 1),
                    _fmt(r["model_trials"], 1),
                    _fmt(r["members"], 1),
                    _fmt(r["model_bytes"] / 1024 if r["model_bytes"] else None, 1),
                    _fmt(r["peak_rss"] / 2**20 if r["peak_rss"] else None, 1),
                    *[_fmt(r[f"ms_{b}"]) for b in (1, 100, 1000)],
                ]
            )
        lines += _table(
            [
                "Arm",
                "Tasks",
                "Errors",
                "Infeasible",
                "Fit s",
                "Trials",
                "Final",
                "Members",
                "KiB",
                "Peak MiB",
                "1",
                "100",
                "1,000",
            ],
            rows,
        )
        if "allowance_checks" in e:
            lines += [
                "### Timing deviations",
                "",
                (
                    "Over and under compare successful fits with the adjusted allowance. Excess seconds "
                    "sum positive deviations only. Floor and ceiling count six and 300 completed final "
                    "trials. The last column counts tasks more than 5% off their cumulative nominal target, "
                    "including unsuccessful attempts. Pairwise timing checks compare the arms directly."
                ),
                "",
            ]
            lines += _table(
                [
                    "Arm",
                    "Over",
                    "Under",
                    "Excess s",
                    "Floor",
                    "Over at floor",
                    "Excess s at floor",
                    "Ceiling",
                    "Off target",
                ],
                [
                    [
                        arm,
                        r["over"],
                        r["under"],
                        _fmt(r["over_seconds"]),
                        r["floor"],
                        r["floor_over"],
                        _fmt(r["floor_over_seconds"]),
                        r["ceiling"],
                        r["outside_5pct"],
                    ]
                    for arm, r in e["allowance_checks"].items()
                ],
            )
        lines += [
            "### Paired results",
            "",
            (
                "The time subset requires at most 5% per-task spread. At fixed trial count, all complete "
                "pairs qualify except for U, which always pays extra. The spread columns compare cumulative training time. Sensitivity replaces "
                "failed fits with a training prior. Infeasible fits remain unavailable."
            ),
            "",
        ]
        rows = []
        for r in e["primary"] + e["other"]:
            rows.append(
                [
                    r["left"] + " vs " + r["right"],
                    r["scope"],
                    f"{r['tasks']}/{r['planned']}",
                    r["wtl"],
                    r["large"],
                    "—" if r["left"] == "U" else r["matched_wtl"],
                    _pct(r["spread"]),
                    _pct(r["subset_spread"]),
                    r["sensitivity_wtl"],
                    " · ".join(r["seeds"]),
                ]
            )
        lines += _table(
            [
                "Contrast",
                "Scope",
                "Tasks",
                "W/T/L",
                "Larger",
                "Subset",
                "Spread",
                "Subset spread",
                "Sensitivity",
                "Seeds 42, 137, 2026",
            ],
            rows,
        )
        lines += ["### Metrics", ""]
        lines += _table(
            ["Contrast", "Metric", "W/T/L", "Subset W/T/L"],
            [[r["left"] + " vs " + r["right"], r["scope"], r["wtl"], r["matched_wtl"]] for r in e["metrics"]],
        )
    if "t8" in entries and "rule_change" in entries["t8"]:
        lines += [
            "## Task rule at longer budgets",
            "",
            "Practical wins, ties and losses for H against C on the same tasks at both budgets. The restricted set checks the 5% timing condition at both levels.",
            "",
        ]
        lines += _table(
            ["Scope", "Tasks", "2×", "8×"],
            [[s, r["tasks"], r["t2"], r["t8"]] for s, r in entries["t8"]["rule_change"].items()],
        )
    lines += [
        "## Hybrid cost at comparable quality",
        "",
        "Median per-task ratios for G divided by D where the scores tie at the practical margin. A value below one means G uses less of that resource. This is a descriptive subset selected by quality.",
        "",
    ]
    lines += _table(
        ["Allowance", "Ties", "Training", "1 row", "100 rows", "1,000 rows", "Bytes"],
        [
            [
                _label(l),
                e["hybrid_cost_on_ties"]["tasks"],
                *[
                    _fmt(e["hybrid_cost_on_ties"][c])
                    for c in ("seconds", "ms_1", "ms_100", "ms_1000", "model_bytes")
                ],
            ]
            for l, e in entries.items()
        ],
    )
    lines += [
        "## Cost of repeating a choice",
        "",
        (
            "Mean cost per fit if the selected full-budget model is held constant and one selection "
            "is shared across the indicated number of uses. Each cell gives seconds / charged trials. "
            "These projections assume a stable problem. I instead reduces the final budget in advance."
        ),
        "",
    ]
    lines += _table(
        ["Allowance", "Cases", "1", "5", "10", "25", "36", "50"],
        [
            [
                _label(level),
                e["cost_projection"]["1"]["cases"],
                *[
                    f"{v['seconds_per_fit']:.2f} / {v['trials_per_fit']:.1f}"
                    for v in e["cost_projection"].values()
                ],
            ]
            for level, e in entries.items()
        ],
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/independent"))
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--levels",
        nargs="+",
        choices=independent_fit.LEVELS,
        default=("t1", "t2", "t4", "t8", "n15", "n30", "n60"),
    )
    args = parser.parse_args()
    output = args.output or args.input
    output.mkdir(exist_ok=True, parents=True)
    context = independent_audit.inputs(args.input)
    entries, frames = {}, []
    for level in args.levels:
        result, frame = analysis(args.input, level, context)
        print(level, result["status"], flush=True)
        entries[level] = result
        frames.append(frame)
    by_level = dict(zip(entries, frames, strict=True))
    if "t2" in entries and "t8" in entries:
        entries["t8"]["rule_change"] = {
            s: budget_change(by_level["t2"], by_level["t8"], qualify=q)
            for s, q in [("Complete", False), ("Within 5%", True)]
        }
    pd.concat(frames, ignore_index=True).to_csv(output / "tasks.csv", index=False)
    (output / "summary.json").write_text(json.dumps(entries, indent=2, allow_nan=False) + "\n")
    (output / "TABLES.md").write_text(tables(entries))


if __name__ == "__main__":
    main()
