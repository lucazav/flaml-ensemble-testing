"""Generate a local, self-contained view of the 50-dataset study."""

import json
from statistics import mean

from ..study105.explore import HTML, LABELS
from ..study105.stats import _fit_totals, read_runs
from . import ARMS, CASES, OUT, REGIMES, arms
from .panel import FROZEN, read
from .stats import groups

NAMES = LABELS | {"adaptive": "Adaptive validation", "scaled": "Stack with standardized logistic regression"}
COLLECTIONS = {"openml": "OpenML and other public sources", "rdata": "Rdatasets", "uci": "UCI"}


def payload(rows, inventory):
    grouped = groups(rows, inventory)
    datasets = []
    for key, m in sorted(inventory.items()):
        fits = {}
        for regime in REGIMES:
            fits[regime] = {}
            for arm in arms(m["metric"]):
                cases = list(grouped[regime, key, arm].values())
                totals = _fit_totals(cases)
                fits[regime][arm] = {
                    "cases": len(cases),
                    "score": mean(r["score"] for r in cases),
                    "seconds": totals["seconds_sum"],
                    "trials": totals["trials_mean"],
                    "members": totals["members_mean"],
                }
        datasets.append(
            {"key": key, "name": m["name"], "panel": m["group"], "metric": m["metric"], "fits": fits}
        )
    return {"datasets": datasets, "arms": {arm: NAMES[arm] for arm in ARMS}, "cases": len(CASES)}


def page(data):
    html = HTML

    def replace_section(start, end, replacement):
        nonlocal html
        a = html.index(start)
        b = html.index(end, a)
        html = html[:a] + replacement + html[b:]

    replace_section(
        '<option value="all">Both panels',
        "</select>",
        '<option value="all">All collections</option>'
        + "".join(f'<option value="{k}">{v}</option>' for k, v in COLLECTIONS.items()),
    )
    replace_section("const panels = ", ";", "const panels = " + json.dumps(COLLECTIONS))
    replace_section("function plannedCount", "function drawRow", "")
    replace_section("const expected = query", "const timed =", "const expected = rows.length;\n  ")
    replace_section(
        "<p>Both panels use",
        "</section>",
        """<p>Adaptive validation first builds a weighted vote. It selects three candidates from that vote's ranking, then considers other models that improve predictions on records where the vote struggled. It repeats validation for up to ten candidates. Repeated validation checks every trial on the same two extra partitions.</p>
  <p>The standardized stack changes the final classifier to a scaler followed by logistic regression with up to 2,000 iterations. It is available for classification only. Select the classification filter to compare all seven methods over the same datasets.</p>
  <p>These filtered summaries are descriptive. See the <a href="REPORT.md">study report</a> for the ten primary comparisons and the <a href="sources.csv">source list</a> for dataset details.</p>
""",
    )
    html = (
        html.replace("FLAML ensemble weight study", "FLAML ensembles on 50 new datasets")
        .replace(
            "Compare 13 procedures across 105 previously studied datasets using fixed trials or measured training time.",
            "Compare seven methods on classification and six on regression. Choose 15 trials or equal total training time across six fits per dataset.",
        )
        .replace("Dataset panel", "Source collection")
        .replace('value="time">Training time', 'value="time">Replayed training time')
        .replace(
            'value="all">All metrics</option>',
            'value="all">All metrics</option><option value="classification">Classification</option>',
        )
        .replace(
            "metric.value === row.metric)",
            """metric.value === row.metric || (metric.value === "classification" && row.metric !== "rmse"))
    && (row.metric !== "rmse" || ![arm.value, comparator.value].includes("scaled"))""",
        )
        .replace('$("arm").value = "full";', '$("arm").value = "adaptive";')
        .replace('$("comparator").value = "stack";', '$("comparator").value = "fast";')
        .replace(
            "No dataset pairs in this view.",
            "No eligible pairs. The standardized stack is available for classification only.",
        )
    )
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return html.replace("__STUDY_DATA__", raw, 1)


if __name__ == "__main__":
    data = payload(read_runs(OUT / "runs.csv"), read(FROZEN)["manifest"])
    (OUT / "explore.html").write_text(page(data), encoding="utf-8")
