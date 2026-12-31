"""Generate all head-to-head counts and resource summaries from the CSV evidence."""

import csv

from ..shortlist.tables import LABELS as OLD_LABELS
from ..study105.tables import LABEL, format_count, grid
from . import ARMS, NEW, OUT
from .stats import REGIMES, SEEDS

LABELS = OLD_LABELS | {
    "adaptive": "Adaptive",
    "no_cost": "Ignore cost",
    "uniform": "Uniform",
    "fixed5": "Fixed 5",
    "same_size": "Same size",
}


def read(name):
    with (OUT / name).open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def tables():
    resources = {(r["regime"], r["arm"]): r for r in read("resources.csv") if r["scope"] == "all"}
    results = {
        (r["regime"], r["arm"], r["comparator"], r["scope"]): r
        for r in read("comparisons.csv")
        if r["cohort"] != "all_time"
    }
    parts = [
        "# Adaptive validation results",
        (
            "Read the [main report](REPORT.md) for the selection rules, conclusions and limitations. "
            "The [interactive explorer](explore.html) compares any pair on individual datasets."
        ),
    ]
    for regime in REGIMES:
        parts.append(f"## {LABEL[regime]}")
        parts.append(
            "Each column represents a new method. The row names the method it is tested against. "
            "Each cell counts **wins / ties / losses for the column method**. A dash means the same "
            "procedure appears on both sides. A practical win requires an AUC gain above 0.001 or "
            "a reduction of more than 1% in log loss or RMSE relative to the row method. "
            "Changing the denominator can move a close result across the threshold."
        )
        for scope, title in (
            ("all", "All 105 datasets"),
            ("roc_auc", "32 binary tasks"),
            ("log_loss", "50 multiclass tasks"),
            ("rmse", "23 regression tasks"),
        ):
            parts.append(f"### {title}")
            parts.append(
                grid(
                    ["Comparator", *[LABELS[a] for a in NEW]],
                    [
                        [
                            LABELS[c],
                            *["—" if a == c else format_count(results[regime, a, c, scope]) for a in NEW],
                        ]
                        for c in ARMS
                    ],
                )
            )
        parts.append("### Training costs")
        parts.append(
            "Each method has 630 cases. Durations are summed seconds. Trials and final model "
            "counts are per-fit means. Selection includes screening. Each column is rounded separately."
        )
        data = []
        for a in ARMS:
            row = resources[regime, a]
            data.append(
                [
                    LABELS[a],
                    *[
                        f"{float(row[f]):.2f}"
                        for f in (
                            "seconds_sum",
                            "search_sum",
                            "repeat_sum",
                            "selection_sum",
                            "post_sum",
                            "trials_mean",
                            "members_mean",
                        )
                    ],
                ]
            )
        parts.append(
            grid(
                [
                    "Method",
                    "Total",
                    "Search",
                    "Extra validation",
                    "Selection",
                    "Final training",
                    "Trials",
                    "Members",
                ],
                data,
            )
        )
    parts.append("## Sensitivity to random seeds")
    parts.append(
        "Each triplet counts wins, ties and losses for Adaptive. Each seed uses the two outer test folds. "
        "The time constraint applies across the six cases together. A reversal means that at least one seed recorded a "
        "practical win and another recorded a practical loss on the same dataset."
    )
    body = []
    for r in results.values():
        if r["primary"] == "True":
            body.append(
                [
                    LABEL[r["regime"]],
                    LABELS[r["comparator"]],
                    *[
                        format_count({k: r[f"seed_{s}_{k}"] for k in ("wins", "ties", "losses")})
                        for s in SEEDS
                    ],
                    r["seed_reversal_tasks"],
                ]
            )
    parts.append(grid(["Budget", "Adaptive vs", *[f"Seed {s}" for s in SEEDS], "Reversals"], body))
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    (OUT / "TABLES.md").write_text(tables(), encoding="utf-8")
