"""Describe how often a procedure closes or opens a practical deficit to the single model."""

from collections import Counter
from itertools import product
from statistics import mean

from ..study69.stats import _effect, _write_csv
from . import ARMS, CASES, OUT
from .stats import REGIMES, _fit_totals, _group_runs, read_runs

SIGNS = {-1: "loss", 0: "tie", 1: "win"}


def transitions(rows):
    grouped, datasets = _group_runs(rows)
    totals = Counter()
    for regime, (key, (_, _, metric)) in product(REGIMES, datasets.items()):
        averages = {}
        elapsed = []
        for arm in ARMS:
            records = [grouped[regime, key, arm][case] for case in CASES]
            elapsed.append(_fit_totals(records)["seconds_sum"])
            averages[arm] = mean(r["score"] for r in records)
        if regime == "time" and max(elapsed) > min(elapsed) * 1.05:
            continue
        signs = {
            arm: SIGNS[_effect(metric, score, averages["single"])["practical_sign"]]
            for arm, score in averages.items()
        }
        for arm in ARMS:
            if arm != "single":
                for scope in ("all", metric):
                    totals[regime, scope, arm, signs["original"], signs[arm]] += 1
    return [
        {
            "regime": regime,
            "scope": scope,
            "arm": arm,
            "original_vs_single": before,
            "arm_vs_single": after,
            "datasets": totals[regime, scope, arm, before, after],
        }
        for regime, scope, arm, before, after in product(
            REGIMES,
            ("all", "roc_auc", "log_loss", "rmse"),
            [a for a in ARMS if a != "single"],
            SIGNS.values(),
            SIGNS.values(),
        )
    ]


def main():
    data = transitions(read_runs())
    _write_csv(OUT / "transitions.csv", data, tuple(data[0]))


if __name__ == "__main__":
    main()
