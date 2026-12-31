"""Generate human-readable source notes and descriptive method comparisons."""

import csv
from collections import Counter

from ..portfolio_report import _table
from . import ARMS, OUT
from .explore import COLLECTIONS, NAMES
from .panel import FROZEN, read

SCOPES = {
    "all": "All eligible problems",
    "classification": "All classification problems",
    "log_loss": "Multiclass classification",
    "roc_auc": "Binary classification",
    "rmse": "Regression",
}
BUDGET = {"trials": "15 search trials", "time": "Matched total training time"}


def sources(inventory):
    counts = Counter(m["group"] for m in inventory.values())
    text = [
        "# The 50 independent prediction problems",
        "",
        "This register identifies the source of each table, the target to predict, the number of usable records and the number of input columns. Each source link points to a description or catalog page. The raw download links and preparation rules below identify the actual data used. Some UCI files come from public mirrors. The [machine-readable manifest](frozen.json) also records checksums, retained column names and the ten partition hashes for each problem.",
        "",
        "The panel draws from "
        + ", ".join(f"{COLLECTIONS[k]} ({v})" for k, v in sorted(counts.items()))
        + ". We compared input distributions against 149 earlier datasets after removing column names and ignoring row and column order. We also checked identifiers, names, source families and available byte hashes. A re-encoded table or shared subset of records can escape these checks.",
        "",
        "Overlap is the percentage of records with an identical input vector in the corresponding training partition, measured over all ten test folds. The benchmark scores folds 0 and 5. The results describe prediction for held-out rows. They do not measure future performance after a change of time, site, population or data collection method.",
        "",
    ]
    for metric in ("log_loss", "roc_auc", "rmse"):
        rows = [m for m in inventory.values() if m["metric"] == metric]
        text += ["## " + SCOPES[metric], ""]
        text += _table(
            ["Key", "Source", "Target", "Rows", "Inputs", "Classes", "Overlap"],
            [
                [
                    m["key"],
                    f"[{m['name']}]({m['url']})",
                    m["target"],
                    m["rows"],
                    m["features"],
                    m["classes"] or "—",
                    f"{100 * m['test_rows_with_train_match'] / m['rows']:.1f}%",
                ]
                for m in rows
            ],
        )
        text += [""]
    text += ["## Preparation by dataset", ""]
    for key, m in inventory.items():
        note = m.get("notes", m.get("note", ""))
        text += [f"### {key} · {m['name']}", "", f"{note} [Data file]({m['data_url']})".strip(), ""]
    return "\n".join(text).rstrip() + "\n"


def read_csv(stem):
    with (OUT / f"{stem}.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def comparisons():
    rows = read_csv("comparisons")
    costs = read_csv("resources")
    text = [
        "# Comparison tables for the independent panel",
        "",
        "Read each result from the row method's perspective. Each cell gives wins, ties and losses in that order. Each dataset contributes its mean test score over two folds and three seeds. A practical win requires an AUC increase above 0.001 or an error reduction above 1% relative to the column method. A loss uses the opposite threshold. The relative threshold changes slightly when you swap methods. A dash means the comparison does not apply.",
        "",
        "The standardized logistic stack applies to classification. Comparisons involving this method cover only classification even in the first table. The other methods share the entire panel. Resource totals are comparable over the same tasks. Each method pays for the work required to train it, including any repeated validation, with test prediction and scoring excluded.",
        "",
        "The [report](REPORT.md) covers the ten primary tests. The remaining comparisons are descriptive. See the [complete comparison data](comparisons.csv) for timing checks, seed counts, intervals and natural score differences. See the [interactive view](explore.html) for individual datasets.",
        "",
        *_table(["Code", "Method"], [[code, NAMES[code]] for code in ARMS]),
        "",
    ]
    for scope, title in SCOPES.items():
        text += [f"## {title}", ""]
        for regime, heading in BUDGET.items():
            text += [f"### {heading}", ""]
            grid = {
                (r["arm"], r["comparator"]): r for r in rows if r["scope"] == scope and r["regime"] == regime
            }
            arms = [arm for arm in ARMS if any(k[0] == arm for k in grid)]

            def cell(a, b, grid=grid):
                if a == b:
                    return "—"
                row = grid[a, b]
                return " / ".join(row[k] for k in ("wins", "ties", "losses"))

            text += _table(["Method", *arms], [[a, *[cell(a, b) for b in arms]] for a in arms])
            subset = [r for r in costs if r["scope"] == scope and r["regime"] == regime]
            text += [
                "",
                *_table(
                    [
                        "Method",
                        "Datasets",
                        "Total seconds",
                        "Trials per fit",
                        "Final models per fit",
                        "Extra validation fits",
                        "Fits with convergence warnings",
                    ],
                    [
                        [
                            r["arm"],
                            r["tasks"],
                            *(f"{float(r[k]):.2f}" for k in ("seconds_sum", "trials_mean", "members_mean")),
                            r["additional_fits"],
                            r["convergence_cases"],
                        ]
                        for r in subset
                    ],
                ),
                "",
            ]
    return "\n".join(text).rstrip() + "\n"


if __name__ == "__main__":
    (OUT / "SOURCES.md").write_text(sources(read(FROZEN)["manifest"]), encoding="utf-8")
    (OUT / "TABLES.md").write_text(comparisons(), encoding="utf-8")
