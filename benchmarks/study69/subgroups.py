"""Descriptive sensitivity checks on the already selected dataset pairs."""

import csv
from collections import Counter, defaultdict
from math import fsum

from .stats import POOLED_TIME_SPREAD, _time_spread


def subgroups(path, extra_panel):
    """Report grouped counts. No additional tests or choices of procedure."""
    with (path / "datasets.csv").open() as source:
        pairs = list(csv.DictReader(source))
    flagged = {
        r["key"]
        for r in pairs
        if r["regime"] == "trials"
        and r["arm"] == "scaled"
        and r["comparator"] == "stack"
        and float(r["comparator_warnings_sum"]) > 0
    }
    groups = defaultdict(list)
    for r in pairs:
        if r["complete"] != "True":
            raise ValueError(f"Incomplete pair for {r['key']}")
        if r["regime"] == "time" and r["matched_time"] != "True":
            continue

        def add(group, point=r):
            groups[point["regime"], point["arm"], point["comparator"], group].append(point)

        add("additional_nine" if r["key"] in extra_panel else "original_sixty")
        if r["metric"] != "rmse":
            add("native_warning" if r["key"] in flagged else "no_native_warning")
    for (regime, arm, comparator, group), points in sorted(groups.items()):
        costs = [fsum(float(r[f"{label}_seconds_sum"]) for r in points) for label in ("arm", "comparator")]
        spread, matched = _time_spread(*costs, POOLED_TIME_SPREAD)
        counts = Counter(int(p["practical_sign"]) for p in points)
        yield {
            "regime": regime,
            "arm": arm,
            "comparator": comparator,
            "group": group,
            "datasets": len(points),
            "wins": counts[1],
            "ties": counts[0],
            "losses": counts[-1],
            "arm_seconds": costs[0],
            "comparator_seconds": costs[1],
            "pooled_time_spread": spread,
            "pooled_time_within_2pct": matched if regime == "time" else None,
        }
