"""Summarize list lengths, screening and retrospective exclusions at identical trial counts."""

from statistics import mean, median

from ..shortlist.diagnostics import diagnostic
from ..study69.stats import _write_csv
from ..study105.archive import read_tables as controls
from ..study105.archive import require
from . import NEW, OUT
from .archive import read_tables, selected
from .stats import read_runs


def decisions(table):
    for record, regime, arm, _, p in selected(table):
        key, fold, seed = record["job"]
        s = p["screen"]
        n = p["trials"]
        opportunity = s["possible"] - s["initial"]
        pilot_rank = sorted(range(n), key=lambda i: (-s["pilot"][i], record["losses"][i], i))
        indices = p["shortlist"]
        yield {
            "regime": regime,
            "arm": arm,
            "key": key,
            "metric": table["metric"],
            "name": table["name"],
            "fold": fold,
            "seed": seed,
            "trials": n,
            "candidates": len(indices),
            "members": p["members"],
            "new_over_pilot_rank": len(set(indices) - set(pilot_rank[: len(indices)])),
            "zero_pilot_weight": sum(s["pilot"][i] == 0 for i in indices),
            "zero_pilot_final": sum(s["pilot"][i] == 0 for i, _ in p["weights"]),
            "reason": s["reason"],
            "opportunity": opportunity,
            "opportunity_share": (s["actual"] - s["initial"]) / opportunity if opportunity > 1e-12 else None,
            "base_coverage": s["base_coverage"],
            "hard_coverage": s["hard_coverage"],
            "screening": p["screening"],
            "repeat": p["repeat"],
            "seconds": p["seconds"],
        }


def summary(data):
    for regime in ("trials", "time"):
        for arm in NEW:
            for scope in ("all", "roc_auc", "log_loss", "rmse"):
                group = [
                    r
                    for r in data
                    if r["regime"] == regime and r["arm"] == arm and scope in ("all", r["metric"])
                ]
                sizes = [r["candidates"] for r in group]
                yield {
                    "regime": regime,
                    "arm": arm,
                    "scope": scope,
                    "cases": len(group),
                    "min": min(sizes),
                    "max": max(sizes),
                    "mean": mean(sizes),
                    "median": median(sizes),
                    **{f"size_{i}": sizes.count(i) for i in range(3, 11)},
                    **{
                        f"stop_{reason}": sum(r["reason"] == reason for r in group)
                        for reason in ("no_gain", "target", "exhausted", "cap", "fixed")
                    },
                    "changed_from_vote": sum(r["new_over_pilot_rank"] > 0 for r in group),
                    "added_zero_weight": sum(r["zero_pilot_final"] > 0 for r in group),
                    "screening_seconds": sum(r["screening"] for r in group),
                    "validation_seconds": sum(r["repeat"] for r in group),
                }


def main():
    rows = {(r["key"], r["fold"], r["seed"], r["arm"]): r for r in read_runs() if r["regime"] == "trials"}
    data, exclusions = [], []
    for table, old in zip(read_tables(), controls(), strict=True):
        data.extend(decisions(table))
        for r, prior in zip(table["records"], old["records"], strict=True):
            for arm in NEW:
                exclusions.append(diagnostic(table, old, r, prior, arm, rows))
    require(len(data) == 6300 and len(exclusions) == 3150, "Incomplete diagnostics")
    for name, body in (("decisions", data), ("lengths", list(summary(data))), ("exclusions", exclusions)):
        _write_csv(OUT / f"{name}.csv", body, tuple(body[0]))


if __name__ == "__main__":
    main()
