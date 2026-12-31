"""Exploratory influence checks after scoring. Repeat the ten Holm tests omitting one dataset."""

import csv
from collections import defaultdict

from ..study69.stats import _holm, _wilcoxon_p, _write_csv
from . import OUT
from .stats import PRIMARY_CONTROLS, REGIMES


def influence(rows):
    groups = defaultdict(dict)
    for r in rows:
        if r["arm"] == "adaptive" and r["comparator"] in PRIMARY_CONTROLS:
            groups[r["regime"], r["comparator"]][r["key"]] = {
                "margin_units": float(r["margin_units"]),
                "sign": int(r["practical_sign"]),
                "name": r["name"],
            }
    inventory = groups["time", "stack"]
    if len(inventory) != 105 or len(groups) != 10 or any(set(g) != set(inventory) for g in groups.values()):
        raise ValueError("Incomplete primary panel")
    for key in sorted(inventory):
        family = []
        for regime in REGIMES:
            for comp in PRIMARY_CONTROLS:
                g = groups[regime, comp]
                remaining = [r for k, r in g.items() if k != key]
                family.append(
                    {
                        "omitted_key": key,
                        "omitted_name": g[key]["name"],
                        "regime": regime,
                        "comparator": comp,
                        "omitted_sign": g[key]["sign"],
                        "net_wins_remaining": sum(r["sign"] for r in remaining),
                        "wilcoxon_p": _wilcoxon_p(remaining),
                    }
                )
        _holm(family)
        yield from family


if __name__ == "__main__":
    with (OUT / "datasets.csv").open(newline="", encoding="utf-8") as handle:
        results = list(influence(csv.DictReader(handle)))
    _write_csv(OUT / "sensitivity.csv", results, tuple(results[0]))
