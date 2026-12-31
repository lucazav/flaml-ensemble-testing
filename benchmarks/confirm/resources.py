"""Account for complete fits separately from the cost of calibrating the time comparison."""

from collections import defaultdict
from math import fsum
from statistics import mean, median

import numpy as np

from ..study69.schedule import gap
from .analysis import write
from .runner import audit, selected


def tables():
    plans, records = audit()
    groups = defaultdict(list)
    used = set()
    for regime, job in selected(plans):
        row = records[job]
        for scope in (row["metric"], "all"):
            groups[regime, scope, row["arm"]].append(row)
        used.add(job)
    for job, row in records.items():
        groups["measured", "all", row["arm"]].append(row)
        if job not in used:
            groups["unused", "all", row["arm"]].append(row)
    summary = []
    for (regime, scope, arm), values in sorted(groups.items()):
        counts = [v["trials"] for v in values]
        base = [records[r["key"], r["fold"], r["seed"], "stack", 15]["seconds"] for r in values]
        spent = [r["seconds"] for r in values]
        entry = {
            "regime": regime,
            "scope": scope,
            "arm": arm,
            "fits": len(values),
            "seconds": fsum(spent),
            "search": fsum(v["search"] for v in values),
            "selection": fsum(v["selection"] for v in values),
            "post": fsum(v["post"] for v in values),
            "trials": sum(counts),
            "mean_trials": mean(counts),
            "median_trials": median(counts),
            "min_trials": min(counts),
            "max_trials": max(counts),
            "mean_members": mean(r["members"] for r in values),
            "single_member": sum(r["members"] == 1 for r in values),
            "warning_fits": sum(r["warnings"] > 0 for r in values),
            "passthrough_fits": sum(r["detail"]["passthrough"] for r in values) if arm != "fast" else None,
        }
        if regime == "time":
            gaps = [gap(x, y) for x, y in zip(base, spent, strict=True)]
            entry.update(
                native_total_gap=gap(fsum(base), fsum(spent)),
                cases_within_5pct=sum(g <= 0.05 for g in gaps),
                median_case_gap=median(gaps),
                p90_case_gap=float(np.percentile(gaps, 90)),
                max_case_gap=max(gaps),
            )
        summary.append(entry)
    write("resources", summary)


if __name__ == "__main__":
    tables()
