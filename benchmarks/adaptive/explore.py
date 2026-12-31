"""Build the offline adaptive validation explorer from the selected study fits."""

import argparse
import json
from pathlib import Path
from statistics import mean

from ..shortlist.explore import LABELS as SHORTLIST_LABELS
from ..study105.explore import HTML as WEIGHT_STUDY_HTML
from ..study105.stats import _fit_totals
from . import ARMS, CASES, NEW, OUT, stats

NEW_LABELS = {
    "adaptive": "Adaptive validation",
    "no_cost": "Adaptive without cost adjustment",
    "uniform": "Adaptive with uniform emphasis",
    "fixed5": "Adaptive with five candidates",
    "same_size": "Pilot vote order at adaptive size",
}

NOTES = """<section class="notes" aria-labelledby="adaptive-methods">
  <h2 id="adaptive-methods">How adaptive validation works</h2>
  <p><strong>Adaptive validation</strong> reserves three candidates ranked by accelerated Caruana vote weight on the original search holdout. Extra candidates are ranked by how much new error improvement they offer across records in a hypothetical 75% pilot and 25% candidate mix. Half the screening weight emphasizes the pilot's hardest quarter. A candidate's additional coverage is divided by the square root of its relative search cost. The shortlist stops at 90% of the additional available coverage, ten candidates, or the end of the search.</p>
  <p><strong>Without cost adjustment</strong> uses the same stopping rule and ranks extra candidates by their raw marginal coverage. <strong>Uniform emphasis</strong> gives the hardest quarter its ordinary share of screening weight. Binary screening still gives equal total weight to each class.</p>
  <p><strong>Five candidates</strong> uses the cost-adjusted ranking to fill up to five places, including when further coverage is zero. <strong>Pilot vote order at adaptive size</strong> computes and pays for the adaptive list length, then takes that many candidates in the pilot vote's order.</p>
  <p>All five methods make their shortlist on the first holdout. They refit retained candidates on two additional 80/20 splits and rebuild the accelerated vote with equal weight on all three splits. The final ensemble can use fewer models than the shortlist contains.</p>
</section>
<section class="notes" aria-labelledby="interpretation">
  <h2 id="interpretation">Reading the comparisons</h2>
  <p>Each dataset contributes one outcome after scores are averaged over two folds and three seeds. Higher ROC AUC is better and lower log loss or RMSE is better. A practical win requires an AUC gain above 0.001 or a loss reduction above 1% relative to the comparator. A practical loss uses the opposite threshold.</p>
  <p>The fixed budget uses 15 completed trials per fit. The timed budget targets the sum of six measured native 15-trial stack fit times per dataset. Offline replay charges each method for its search, selection, any extra validation and final fits. Test prediction and scoring are outside the budget. The totals provide no deadline guarantee for individual fits.</p>
  <p>Timed comparisons use the actual training totals of the selected pair. A dataset qualifies when its gap is 5% or less. The selected scope needs complete qualifying coverage and a pooled gap of 2% or less.</p>
  <p>Both panels use previously studied datasets. The explorer shows descriptive outcomes for the current filters. The 10 primary tests compare adaptive validation with the best single, accelerated Caruana, native FLAML stacking, repeated validation on every candidate and Top 5 by first-vote weight under both budgets. The published table includes Holm-adjusted p-values and 95% net win intervals. An improvement claim requires complete qualifying coverage, a positive lower interval bound and adjusted p below 0.05. <a href="comparisons.csv">Download the comparison table</a>.</p>
</section>"""


def _template():
    before, marker, tail = WEIGHT_STUDY_HTML.partition(
        '<section class="notes" aria-labelledby="interpretation">'
    )
    _, ending, after = tail.partition("</section>")
    if not marker or not ending:
        raise ValueError("The base explorer's notes section could not be located.")
    return (
        (before + NOTES + after)
        .replace("FLAML ensemble weight study", "Adaptive validation for FLAML ensembles")
        .replace(
            "Compare 13 procedures across 105 previously studied datasets using fixed trials or measured training time.",
            f"Compare {len(ARMS)} FLAML methods across 105 previously studied datasets using 15 trials or replayed training time.",
        )
        .replace(
            '<option value="time">Training time</option>',
            '<option value="time">Replayed training time</option>',
        )
        .replace('$("arm").value = "full";', '$("arm").value = "adaptive";')
        .replace('$("comparator").value = "stack";', '$("comparator").value = "fast";')
    )


def _data(rows):
    grouped, datasets = stats._group_runs(rows)
    result = []
    for key, (panel, name, metric) in datasets.items():
        fits = {}
        for regime in stats.REGIMES:
            for arm in ARMS:
                cases = grouped.get((regime, key, arm), {})
                if not cases:
                    continue
                entry = {"cases": len(cases)}
                if len(cases) == len(CASES):
                    observations = [cases[case] for case in CASES]
                    totals = _fit_totals(observations)
                    entry.update(
                        score=mean(float(row["score"]) for row in observations),
                        seconds=totals["seconds_sum"],
                        trials=totals["trials_mean"],
                        members=totals["members_mean"],
                    )
                fits.setdefault(regime, {})[arm] = entry
        result.append({"key": key, "panel": panel, "name": name, "metric": metric, "fits": fits})
    labels = SHORTLIST_LABELS | {arm: NEW_LABELS[arm] for arm in NEW}
    return {
        "datasets": result,
        "expected": stats.PANEL_COUNTS,
        "arms": {arm: labels[arm] for arm in ARMS},
        "cases": len(CASES),
    }


def generate(runs=OUT / "runs.csv", output=OUT / "explore.html"):
    """Write a standalone HTML file and return its path."""
    data = _data(stats.read_runs(runs))
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(_template().replace("__STUDY_DATA__", payload, 1), encoding="utf-8")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=OUT / "runs.csv")
    parser.add_argument("--out", type=Path, default=OUT / "explore.html")
    args = parser.parse_args(argv)
    print(generate(args.runs, args.out))


if __name__ == "__main__":
    main()
