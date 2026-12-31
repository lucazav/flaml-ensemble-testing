"""Inspect exclusions at a fixed search history after all test scores are available."""

from statistics import mean

from ..study69.stats import _effect, _write_csv
from ..study105.archive import read_tables as controls
from ..study105.archive import require
from . import NEW, OUT
from .archive import read_tables
from .stats import read_runs


def diagnostic(table, old, r, prior, arm, rows):
    key, fold, seed = r["job"]
    require(prior["job"] == r["job"] and table["key"] == old["key"] == key, "Paired records required")
    base = prior["probes"]["repeated"]["15"]
    short = r["probes"][arm]["15"]
    kept = set(short["shortlist"])
    missed = {i: w for i, w in base["weights"] if i not in kept}
    first = min(range(15), key=r["losses"].__getitem__)
    highest = max(w for _, w in base["weights"])
    result = rows[key, fold, seed, arm]
    comparator = rows[key, fold, seed, "repeated"]
    return {
        "arm": arm,
        "key": key,
        "metric": table["metric"],
        "name": table["name"],
        "fold": fold,
        "seed": seed,
        "kept_count": len(kept),
        "first_holdout_best_kept": first in kept,
        "repeated_members": len(base["weights"]),
        "missed_members": len(missed),
        "missed_weight": sum(missed.values()),
        "largest_weight_member_kept": any(i in kept and w == highest for i, w in base["weights"]),
        "identical_predictions": result["predictions"] == comparator["predictions"],
        "score": result["score"],
        "repeated_score": comparator["score"],
        **_effect(table["metric"], result["score"], comparator["score"]),
    }


def summarize(data):
    for arm in NEW:
        for scope in ("all", "roc_auc", "log_loss", "rmse"):
            group = [r for r in data if r["arm"] == arm and scope in ("all", r["metric"])]
            for subset in ("all", "excluded", "retained"):
                points = [
                    r for r in group if subset == "all" or (subset == "excluded") == bool(r["missed_members"])
                ]
                yield {
                    "arm": arm,
                    "scope": scope,
                    "subset": subset,
                    "cases": len(points),
                    "mean_missed_weight": mean(r["missed_weight"] for r in points) if points else None,
                    "largest_weight_member_kept": sum(r["largest_weight_member_kept"] for r in points),
                    "identical_predictions": sum(r["identical_predictions"] for r in points),
                    **{
                        label: sum(r["practical_sign"] == sign for r in points)
                        for sign, label in [(1, "wins"), (0, "ties"), (-1, "losses")]
                    },
                }


def main():
    rows = {(r["key"], r["fold"], r["seed"], r["arm"]): r for r in read_runs() if r["regime"] == "trials"}
    data = [
        diagnostic(table, old, r, prior, arm, rows)
        for table, old in zip(read_tables(), controls(), strict=True)
        for r, prior in zip(table["records"], old["records"], strict=True)
        for arm in NEW
    ]
    require(len(data) == 3150, "Incomplete fixed-trial diagnostics")
    _write_csv(OUT / "exclusions.csv", data, tuple(data[0]))
    summary = list(summarize(data))
    _write_csv(OUT / "exclusion_summary.csv", summary, tuple(summary[0]))


if __name__ == "__main__":
    main()
