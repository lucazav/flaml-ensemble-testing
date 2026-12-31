"""Generate human-readable ablation tables from the audited observations."""

import json

import numpy as np
import pandas as pd

from ..portfolio_report import _counts, _delta, _table, _wtl
from .report import KINDS, OUT, STARTS, aggregate, manifest, read

LABELS = {
    "A": "A · Native stack",
    "B": "B · Original vote",
    "C": "C · Three-fold validation",
    "D": "D · Static specialists",
    "E": "E · Regional routing",
    "F": "F · Calibration",
    "G": "G · Continuous weights",
    "H": "H · Frozen combination",
}
NAMES = ["CFO", "Three starts", "Six starts"]
REGIMES = {"trials": "15 trials", "time": "Time matching"}
TYPES = {"roc_auc": "Binary", "log_loss": "Multiclass", "rmse": "Regression"}


def format_result(r):
    value = r["wtl"]
    if r["regime"] == "time" and not r["matched"]:
        value += f" ({r['matched_tasks']}/{r['tasks']} within 5%)"
    return value


def case_sensitivity(obs, size):
    """Keep the original equal weight per dataset and require at least one pair for each seed."""
    time = obs[(obs.regime == "time") & (obs["size"] == size)]
    by = ["key", "seed", "fold", "metric"]
    a = time[time.arm == "A"].set_index(by)
    h = time[time.arm == "H"].set_index(by)
    both = h[["seconds", "score"]].add_suffix("_h").join(a[["seconds", "score"]].add_suffix("_a"))
    ok = both[(both.seconds_h / both.seconds_a).between(1 / 1.05, 1.05)]
    seeds = ok.groupby(["key", "metric", "seed"]).mean()
    tasks = seeds.groupby(["key", "metric"]).mean()[seeds.groupby(["key", "metric"]).size() == 3]
    counts = _counts(
        _delta(metric, r.score_h, r.score_a)["practical_sign"] for (_, metric), r in tasks.iterrows()
    )
    return len(ok), len(both), len(tasks), _wtl(counts)


def contrast_tables(summary):
    rows = {(r["regime"], r["size"], r["left"], r["right"], r["scope"]): r for r in summary["comparisons"]}
    out = []
    for regime, title in REGIMES.items():
        out += [f"### {title}", ""]
        for reference, variants in (("A", "BCDEFGH"), ("B", "CDEFGH")):
            out += [f"**Compared with {LABELS[reference][4:]}**", ""]
            out += _table(
                ["Candidate", *NAMES],
                [
                    [LABELS[arm], *[format_result(rows[regime, s, arm, reference, "all"]) for s in STARTS]]
                    for arm in variants
                ],
            )
        out += ["**Individual changes compared with the original vote, by task type**", ""]
        fields = []
        for metric in KINDS:
            for arm in "CDEFGH":
                if arm == "F" and metric == "rmse":
                    continue
                fields.append(
                    [
                        TYPES[metric],
                        LABELS[arm],
                        *[format_result(rows[regime, s, arm, "B", metric]) for s in STARTS],
                    ]
                )
        out += _table(["Task", "Candidate", *NAMES], fields)
        out += [
            "**Frozen combination compared with native stacking, by task type**",
            "",
            "Each entry gives wins, ties and losses followed by the median change across datasets. Positive changes favor the vote. Binary changes are absolute AUC differences. Other changes are relative reductions in error.",
            "",
        ]
        fields = []
        for metric in KINDS:
            line = [TYPES[metric]]
            for s in STARTS:
                r = rows[regime, s, "H", "A", metric]
                gain = r["median_gain"]
                line.append(
                    format_result(r) + " · " + (f"{gain:+.5f}" if metric == "roc_auc" else f"{gain:+.2%}")
                )
            fields.append(line)
        out += _table(["Task", *NAMES], fields)
        out += [
            "**Frozen combination compared with native stacking, by seed**",
            "",
            "These are sensitivity checks using the two outer folds for each seed. Time was balanced across all six cases together.",
            "",
        ]
        out += _table(
            ["Start", "Seed 42", "Seed 137", "Seed 2026", "All seeds"],
            [
                [
                    name,
                    *rows[regime, s, "H", "A", "all"]["seeds"],
                    format_result(rows[regime, s, "H", "A", "all"]),
                ]
                for s, name in zip(STARTS, NAMES, strict=True)
            ],
        )
    return out


def start_changes(tasks):
    """Compare initializations only at a common trial count."""
    fixed = tasks[tasks.regime == "trials"]
    rows = []
    for arm in "ABH":
        sub = fixed[fixed.arm == arm]
        scores = sub.pivot(index=["key", "metric"], columns="size", values="score")
        costs = sub.groupby("size").seconds.sum()
        for candidate, reference in [(3, 0), (6, 0), (6, 3)]:
            counts = _counts(
                _delta(metric, row[candidate], row[reference])["practical_sign"]
                for (_, metric), row in scores.iterrows()
            )
            first, second = (NAMES[list(STARTS).index(i)] for i in [candidate, reference])
            rows.append(
                [LABELS[arm], first, second, _wtl(counts), f"{costs[candidate] / costs[reference]:.3f}×"]
            )
    return [
        "### Effect of the portfolio with 15 trials",
        "",
        "These rows change the starting points while keeping the ensemble method fixed. The cost ratio divides total candidate training time by total reference training time. In the time experiment each initialization has its own stack allowance, so comparing different starts there would also change the budget.",
        "",
        *_table(["Method", "Candidate", "Reference", "Wins / ties / losses", "Cost ratio"], rows),
    ]


def resources(phase, obs):
    cost = pd.read_csv(OUT / f"{phase}-cost.csv").set_index(["regime", "size", "arm"])
    out = [
        "### Resource use",
        "",
        "Training seconds and trials are means over individual cases. Members and latency are medians. Time ratios use the total cost divided by the stack allowance on the same eligible cases. The last column counts individual cases within the 5% timing margin. The protocol checks the sum per dataset across six cases and the panel total.",
        "",
    ]
    lines = []
    for s, name in zip(STARTS, NAMES, strict=True):
        for arm, label in LABELS.items():
            fixed = cost.loc["trials", s, arm]
            time = cost.loc["time", s, arm]
            subset = obs[(obs["size"] == s) & (obs.arm == arm) & (obs.regime == "time")]
            allowance = subset.budget.sum()
            lines.append(
                [
                    name,
                    label,
                    f"{fixed.mean_seconds:.3f}",
                    f"{fixed.seconds / allowance:.2f}×",
                    f"{time.mean_trials:.1f}",
                    f"{time.mean_seconds:.3f}",
                    f"{time.seconds / allowance:.3f}×",
                    f"{time.median_members:g}",
                    f"{time.median_ms:.2f}",
                    f"{time.within_5pct:.0f}/{time.runs:.0f}",
                ]
            )
    out += _table(
        [
            "Start",
            "Arm",
            "15 trials, s",
            "15 trials, ratio",
            "Timed trials",
            "Timed s",
            "Timed ratio",
            "Timed members",
            "Timed ms¹",
            "Cases within 5%",
        ],
        lines,
    )
    out += [
        "¹ Single-row prediction time is a sum of measured components for the votes and a direct measurement for stacking.",
        "",
        "### Additional check on individual timing",
        "",
        "Here we discard individual H versus A pairs outside 5%, average the remaining folds within seed and keep a dataset only if all three seeds remain. Selection is based on time alone. This changes which cases contribute and is exploratory.",
        "",
    ]
    lines = []
    for s, name in zip(STARTS, NAMES, strict=True):
        kept, n, tasks, counts = case_sensitivity(obs, s)
        lines.append([name, f"{kept}/{n}", tasks, counts])
    out += _table(["Start", "Cases kept", "Datasets kept", "H vs A"], lines)
    return out


def region_checks(obs):
    out = [
        "### What happened when routing was available",
        "",
        "For E a partition must pass the inner validation screen. The method can still set both local weights to zero. A case is active if at least one of the two regions has positive local weight. The last column gives the median of the positive shares only.",
        "",
    ]
    fields = []
    for regime, title in REGIMES.items():
        for size, name in zip(STARTS, NAMES, strict=True):
            block = obs[(obs.arm == "E") & (obs["size"] == size) & (obs.regime == regime)]
            shares = [a for pair in block.alpha for a in pair if a > 0]
            active = block.alpha.map(lambda a: any(v > 0 for v in a))
            fields.append(
                [
                    title,
                    name,
                    len(block),
                    block.partition.notna().sum(),
                    active.sum(),
                    f"{np.median(shares):.1%}" if shares else "—",
                ]
            )
    return out + _table(
        ["Limit", "Start", "Cases", "Screen passed", "Active cases", "Positive share"], fields
    )


def external(tasks):
    out = [
        "## Individual external scores",
        "",
        "Each score is a mean over the two folds and three seeds. For each dataset the three rows correspond to three different starting conditions. Higher AUC is better and lower log loss or RMSE is better. The full precision values for every arm are in [large-datasets.csv](large-datasets.csv).",
        "",
    ]
    info = manifest("large")
    for regime, title in REGIMES.items():
        out += [f"### External scores under {title.lower()}", ""]
        matrix = tasks[tasks.regime == regime].pivot(index=["key", "size"], columns="arm", values="score")
        fields = []
        for (key, s), r in matrix.iterrows():
            meta = info[key]
            metric = meta["metric"]
            delta = _delta(metric, r.H, r.A)
            gain = delta.get("auc_difference") if metric == "roc_auc" else delta["relative_loss_reduction"]
            fields.append(
                [
                    f"[{meta['name']}]({meta['url']})",
                    NAMES[list(STARTS).index(s)],
                    metric,
                    f"{r.A:.6f}",
                    f"{r.B:.6f}",
                    f"{r.H:.6f}",
                    f"{gain:+.5f}" if metric == "roc_auc" else f"{gain:+.2%}",
                    {1: "Win", 0: "Tie", -1: "Loss"}[delta["practical_sign"]],
                ]
            )
        out += _table(
            ["Dataset", "Start", "Metric", "A stack", "B vote", "H frozen", "H gain vs A", "H vs A"], fields
        )
    return out


def main():
    out = [
        "# Matched-start ablation tables",
        "",
        "Read the [main report](REPORT.md) for conclusions and the [research guide](../../benchmarks/specialists/README.md) for definitions. Counts are wins / practical ties / losses for the candidate named in the row, one vote per dataset. A win requires more than 0.001 additional binary ROC AUC or more than 1% relative reduction in log loss or RMSE. The reverse changes are losses. Calibration only applies to classification.",
        "",
        "Results include the full planned comparisons. A parenthesis flags an incomplete time match. The [development](dev-summary.json) and [external](large-summary.json) summaries also give counts on the matched subset, aggregate timing differences and the individual components of each statistical test.",
        "",
    ]
    for phase, title in [("dev", "Development on 60 datasets"), ("large", "Validation on nine new datasets")]:
        obs = read(phase)
        out += [f"## {title}", ""]
        out += contrast_tables(json.loads((OUT / f"{phase}-summary.json").read_text()))
        out += start_changes(aggregate(obs))
        out += resources(phase, obs)
        out += region_checks(obs)
        if phase == "large":
            out += external(aggregate(obs))
    (OUT / "TABLES.md").write_text("\n".join(out))


if __name__ == "__main__":
    main()
