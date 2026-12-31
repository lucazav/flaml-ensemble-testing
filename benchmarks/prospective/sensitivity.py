"""Descriptive influence of individual datasets on the ten adjusted tests after scoring."""

from collections import defaultdict

from ..study69.stats import _holm, _wilcoxon_p, _write_csv
from ..study105.archive import require
from . import OUT, PRIMARY, REGIMES
from .panel import FROZEN, read
from .tables import read_csv


def leave_one_out(rows, inventory):
    points = defaultdict(dict)
    for r in rows:
        if r["arm"] == "adaptive" and r["comparator"] in PRIMARY:
            points[r["regime"], r["comparator"]][r["key"]] = {"margin_units": float(r["margin_units"])}
    for excluded, meta in sorted(inventory.items()):
        family = []
        for regime in REGIMES:
            for other in PRIMARY:
                group = points[regime, other]
                eligible = {key for key, m in inventory.items() if other != "scaled" or m["metric"] != "rmse"}
                require(set(group) == eligible, "Primary cohort mismatch")
                remaining = [p for key, p in group.items() if key != excluded]
                family.append(
                    {
                        "omitted_key": excluded,
                        "omitted_name": meta["name"],
                        "regime": regime,
                        "comparator": other,
                        "remaining": len(remaining),
                        "wilcoxon_p": _wilcoxon_p(remaining),
                    }
                )
        _holm(family)
        yield from family


if __name__ == "__main__":
    rows = list(leave_one_out(read_csv("datasets"), read(FROZEN)["manifest"]))
    _write_csv(OUT / "sensitivity.csv", rows, tuple(rows[0]))
    for regime in REGIMES:
        for other in PRIMARY:
            values = [r["holm_p"] for r in rows if r["regime"] == regime and r["comparator"] == other]
            print(regime, other, sum(p < 0.05 for p in values), "of", len(values), min(values), max(values))
