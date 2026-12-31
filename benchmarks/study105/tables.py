"""Generate human-readable comparison tables from the published CSV files."""

import csv

from . import ARMS, OUT
from .stats import ABLATION_CONTRASTS, CONTROLS, REGIMES

NAMES = {
    "single": "Best single model",
    "stack": "Native stacking",
    "original": "Original Caruana",
    "fast": "Accelerated Caruana",
    "guard": "Single-model check",
    "continuous": "Continuous weights",
    "metric": "Metric-specific weights",
    "regularized": "Regularized weights",
    "repeated": "Repeated validation",
    "repeat_reg": "Repeated and regularized",
    "stable": "Stability check",
    "full": "Full procedure",
    "blend": "Equal blend",
}
LABEL = {"trials": "15 trials", "time": "Matched time"}


def rows(name):
    with (OUT / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def grid(headers, body):
    return "\n".join("| " + " | ".join(row) + " |" for row in (headers, ["---"] * len(headers), *body))


def format_count(row):
    return " / ".join(row[k] for k in ("wins", "ties", "losses"))


def tables():
    resources = {(r["regime"], r["arm"]): r for r in rows("resources") if r["scope"] == "all"}
    results = {
        (r["regime"], r["arm"], r["comparator"], r["scope"]): r
        for r in rows("comparisons")
        if r["cohort"] != "all_time"
    }
    parts = [
        "# Detailed results for all 13 procedures",
        (
            "Each group of three numbers gives **wins / ties / losses** for the method named on the left. "
            "A dataset contributes once after the six test scores have been averaged. The practical margin "
            "is 0.001 in ROC AUC or 1% of the comparator's loss or error. A dash means the same method "
            "is on both sides. The matched-time tables use the pairs that qualified for that comparison. "
            "The [main report](REPORT.md) explains the primary hypotheses and timing coverage."
        ),
    ]
    for regime in REGIMES:
        parts.append(f"## {LABEL[regime]} against the three baselines")

        def line(arm, regime=regime):
            info = resources[regime, arm]
            return [
                NAMES[arm],
                *[
                    "—" if comp == arm else format_count(results[regime, arm, comp, "all"])
                    for comp in CONTROLS
                ],
                f"{float(info['seconds_sum']):.1f}",
                f"{float(info['trials_mean']):.2f}",
                f"{float(info['members_mean']):.2f}",
                info["single_member_fits"],
            ]

        parts.append(
            "Seconds are the sum of training costs for the 630 cases. Trials and members are per-fit averages. "
            "The last column counts fits that used just one member, including times when the vote itself selected one model."
        )
        parts.append(
            grid(
                [
                    "Method",
                    "vs single",
                    "vs original",
                    "vs stack",
                    "Seconds",
                    "Trials",
                    "Members",
                    "One member",
                ],
                [line(a) for a in ARMS],
            )
        )
        parts.append(f"### {LABEL[regime]} by task type against native stacking")
        parts.append(
            grid(
                ["Method", "Binary (32)", "Multiclass (50)", "Regression (23)"],
                [
                    [
                        NAMES[a],
                        *[
                            format_count(results[regime, a, "stack", m])
                            for m in ("roc_auc", "log_loss", "rmse")
                        ],
                    ]
                    for a in ARMS
                    if a != "stack"
                ],
            )
        )
        parts.append(f"### {LABEL[regime]} against the immediate comparison method")
        parts.append(
            "In the timed comparison the two methods can spend their allowance on different numbers of trials. "
            "The 15-trial table is better suited to isolating changes to the selection decision."
        )
        parts.append(
            grid(
                ["Method", "Comparison", "All", "Binary", "Multiclass", "Regression"],
                [
                    [
                        NAMES[a],
                        NAMES[c],
                        *[
                            format_count(results[regime, a, c, m])
                            for m in ("all", "roc_auc", "log_loss", "rmse")
                        ],
                    ]
                    for a, c in ABLATION_CONTRASTS
                ],
            )
        )
    parts.append("## Sensitivity to the random seed")
    parts.append(
        "Each seed uses both outer folds. A reversal means that at least one seed recorded a practical win "
        "and another recorded a practical loss on the same dataset. Seed-specific time totals were not matched separately."
    )
    parts.append(
        grid(
            ["Budget", "Full procedure vs", "Seed 42", "Seed 137", "Seed 2026", "Reversals"],
            [
                [
                    LABEL[r["regime"]],
                    NAMES[r["comparator"]],
                    *[
                        " / ".join(r[f"seed_{s}_{v}"] for v in ("wins", "ties", "losses"))
                        for s in (42, 137, 2026)
                    ],
                    r["seed_reversal_tasks"],
                ]
                for r in results.values()
                if r["primary"] == "True"
            ],
        )
    )
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    (OUT / "TABLES.md").write_text(tables(), encoding="utf-8")
