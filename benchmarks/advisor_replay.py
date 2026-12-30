"""Descriptive replay on frozen outer scores. No new fits or tuning."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .portfolio_report import _counts, _delta, _table, _wtl
from .timed import SEEDS

PAIRS = Path(__file__).resolve().parents[1] / "results/expanded_portfolio/main/paired.csv"
DIGEST = "a1e627bf5c7d8425f7b67c511eca9dbef195e88aa01a6164c906b7fdb0ef073b"
ARMS = ("cfo", "three", "six")


def choices(paired):
    """Select a vote by task type or by inner score, in CFO/three/six tie order."""
    rule = np.where(paired.metric == "rmse", "six", "three")
    scores = paired[[m + "_validation_vote" for m in ARMS]].to_numpy()
    loss = np.where((paired.metric == "roc_auc").to_numpy()[:, None], -scores, scores)
    return rule, np.take(ARMS, loss.argmin(axis=1))


def _record(rows, candidate, reference, sign="practical_sign"):
    # The frozen archive has complete pairs and equal seeds in all folds.
    means = rows.groupby(["metric", "task_id", "fold"])[[candidate, reference]].mean()
    tasks = means.groupby(level=["metric", "task_id"]).mean()
    return _wtl(_counts(_delta(metric, a, b)[sign] for (metric, _), a, b in tasks.itertuples(name=None)))


def _cell(data):
    rows = data.copy()
    rule, pick = choices(rows)
    for name, arms, suffix in [
        ("rule", rule, ""),
        ("rule_seconds", rule, "_seconds"),
        ("auto", rule, "_auto"),
        ("pick", pick, ""),
    ]:
        rows[name] = np.select([arms == m for m in ARMS], [rows[m + suffix] for m in ARMS])
    times = rows.groupby("task_id")[["rule_seconds", "cfo_seconds"]].sum()
    return {
        **{f"rule_{m}": _record(rows, "rule", m) for m in ARMS},
        "rule_cfo_large": _record(rows, "rule", "cfo", "conservative_sign"),
        "by_seed": [_record(rows[rows.seed == seed], "rule", "cfo") for seed in SEEDS],
        "rule_seconds": rows.rule_seconds.sum(),
        "cfo_seconds": rows.cfo_seconds.sum(),
        "max_task_spread": (times.max(axis=1) / times.min(axis=1) - 1).max(),
        "auto_rule": _record(rows, "auto", "rule"),
        "pick_rule": _record(rows, "pick", "rule"),
        "pick_seconds": sum(rows[m + "_seconds"].sum() for m in ARMS),
    }


def replay():
    if hashlib.sha256(PAIRS.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected the frozen 1,410 complete cases in the expanded portfolio study")
    rows = pd.read_csv(PAIRS)
    return {
        "Original" if level == "original" else f"Later {level}×": _cell(rows[rows.level == level])
        for level in ("original", "1", "2", "4")
    }


def report():
    cells = replay()
    lines = [
        "# Choosing warm starts by task type",
        "",
        (
            "This exploratory replay uses the [1,410 saved cases](../expanded_portfolio/main/paired.csv) "
            "from the [six-start comparison](../expanded_portfolio/README.md). We formulated the rule "
            "after inspecting those tasks. It chooses the three-start vote for both classification "
            "metrics and the six-start vote for RMSE. All arms use CFO and the original Caruana vote."
        ),
        "",
        (
            "Each cell counts task wins / ties / losses for the first method after averaging seeds "
            "within folds and folds within tasks. The practical margins are 0.001 AUC and 1% relative loss. "
            "The larger margins are 0.005 and 5%. The last column shows each search seed separately."
        ),
        "",
    ]
    lines += _table(
        ["Panel", "Rule vs CFO", "vs three", "vs six", "vs CFO, larger margins", "vs CFO at 42, 137, 2026"],
        [
            [k, v["rule_cfo"], v["rule_three"], v["rule_six"], v["rule_cfo_large"], " · ".join(v["by_seed"])]
            for k, v in cells.items()
        ],
    )
    lines += [
        "## What an inner score can decide",
        "",
        (
            "Auto uses the chosen arm's validation gate between its own single winner and its vote. "
            "Pick fits all three arms on each fold and seed and keeps the vote with the best inner "
            "validation score. Exact ties favor CFO, then three, then six. Both are evaluated using "
            "the corresponding outer predictions. Pick costs approximately three times as much. "
            "The training pilot in the [decision guide](../../docs/decision-guide.md) uses additional "
            "held-out training folds and is a separate procedure."
        ),
        "",
        (
            "Fit seconds sum complete fits, including selection and refits. Rule and CFO each pay for "
            "one search per case. The spread is the largest task-level ratio of longer to shorter "
            "cumulative fit time minus one for Rule versus CFO."
        ),
        "",
    ]
    lines += _table(
        ["Panel", "Rule s", "CFO s", "Max spread", "Auto vs Rule", "Pick vs Rule", "Pick s"],
        [
            [
                k,
                f"{v['rule_seconds']:.2f}",
                f"{v['cfo_seconds']:.2f}",
                f"{v['max_task_spread']:.2%}",
                v["auto_rule"],
                v["pick_rule"],
                f"{v['pick_seconds']:.2f}",
            ]
            for k, v in cells.items()
        ],
    )
    lines.append("Regenerate from the checkout with `python -m benchmarks.advisor_replay`.")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
