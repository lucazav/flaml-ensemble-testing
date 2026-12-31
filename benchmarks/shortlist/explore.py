"""Build the offline shortlist explorer from the selected study fits."""

import argparse
import json
from pathlib import Path
from statistics import mean

from ..study105.explore import HTML as WEIGHT_STUDY_HTML
from ..study105.explore import LABELS as WEIGHT_STUDY_LABELS
from ..study105.stats import _fit_totals
from . import ARMS, CASES, OUT, stats

LABELS = WEIGHT_STUDY_LABELS | {
    "top3": "Top 3 by loss, three splits",
    "top5": "Top 5 by loss, three splits",
    "top8": "Top 8 by loss, three splits",
    "vote5": "Top 5 by vote weight, three splits",
    "screen5": "Top 5 by loss, one split",
}

NOTES = """<section class="notes" aria-labelledby="shortlist-methods">
  <h2 id="shortlist-methods">How the shortlists work</h2>
  <p><strong>Top 3, Top 5, and Top 8</strong> keep up to that many candidates with the lowest loss on the search holdout. Each retained candidate is fitted on two more splits. The accelerated Caruana vote then gives the three splits equal weight.</p>
  <p><strong>Top 5 by vote weight</strong> uses the first holdout's Caruana weights to rank candidates. Ties use lower loss and then earlier trial order, including for candidates with zero weight. The vote is rebuilt using the retained candidates on three splits.</p>
  <p><strong>Top 5 by loss, one split</strong> uses the same shortlist as the three-split Top 5 by loss, then builds the vote using only the search holdout. The final vote can use fewer models than the shortlist contains.</p>
</section>
<section class="notes" aria-labelledby="interpretation">
  <h2 id="interpretation">Reading the comparisons</h2>
  <p>Each dataset contributes one outcome after averaging two folds and three seeds. Higher ROC AUC is better and lower log loss or RMSE is better. A practical win requires an AUC gain above 0.001 or a loss reduction above 1% relative to the comparator. A practical loss uses the opposite threshold.</p>
  <p>Training time is an offline replay of measured searches, screening, additional validation, vote selection and final fits. Each method is charged for its own work even when probes share measurements. The target is the sum of six native 15-trial stack fit times for each dataset. Test prediction and scoring are outside the budget. The totals provide no deadline guarantee for individual fits.</p>
  <p>The timed view compares the actual sums of the two selected methods. A dataset pair qualifies at a gap of 5% or less. The full selected scope needs complete coverage and a pooled gap of 2% or less.</p>
  <p>Both panels use previously studied datasets. The explorer shows descriptive outcomes for the current filters. The 10 primary tests compare the three-split Top 5 by loss with the best single, original Caruana, accelerated Caruana, native FLAML stacking and repeated validation on every candidate under both budgets. The comparison table gives Holm-adjusted p-values and bootstrap intervals. <a href="comparisons.csv">Download the comparison table</a>.</p>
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
        .replace("FLAML ensemble weight study", "Shortlisting for repeated validation")
        .replace(
            "Compare 13 procedures across 105 previously studied datasets using fixed trials or measured training time.",
            f"Compare {len(ARMS)} FLAML methods across 105 previously studied datasets using 15 trials or replayed training time.",
        )
        .replace(
            '<option value="time">Training time</option>',
            '<option value="time">Replayed training time</option>',
        )
        .replace('$("arm").value = "full";', '$("arm").value = "top5";')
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
    return {
        "datasets": result,
        "expected": stats.PANEL_COUNTS,
        "arms": {arm: LABELS[arm] for arm in ARMS},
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
