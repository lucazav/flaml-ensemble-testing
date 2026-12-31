"""Audit decision rules, replay temporal allocations and seal the schedules before scoring."""

import gzip
import json
from collections import Counter
from math import fsum, isclose, isfinite
from statistics import median

import numpy as np

from ..shortlist.archive import read_tables as shortlist_tables
from ..study105.allocate import clock
from ..study105.archive import read_tables as controls
from ..study105.archive import require
from ..study105.collect import fingerprint, lock
from ..study105.schedule import gap, schedule
from . import ARMS, CASES, NEW, OUT
from .allocate import identity, plan_path, project
from .select import CORE, extend, order, prices, stop

PLANS = OUT / "plans.jsonl.gz"
FILES = (PLANS, OUT / "methods.json")


def read_tables():
    with gzip.open(PLANS, "rt", encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def selected(table):
    for i, r in enumerate(table["records"]):
        for regime in ("trials", "time"):
            for arm in NEW:
                n = 15 if regime == "trials" else table["selected"][arm]["trials"][i]
                yield r, regime, arm, table["budgets"][i], r["probes"][arm][str(n)]


def check_screen(arm, n, p, r, src):
    screen = p["screen"]
    pilot = screen["pilot"]
    require(len(pilot) == n and min(pilot) >= 0 and isclose(sum(pilot), 1), "Pilot weights")
    losses = r["losses"]
    rank = order(pilot, losses)
    if n == 15:
        old = src["probes"]["fast"]["15"]
        require(
            {i: w for i, w in enumerate(pilot) if w > 0} == dict(old["weights"]),
            "Pilot and archived accelerated vote disagree",
        )
    price = np.ones(n) if arm == "no_cost" else prices(src["times"][:n])
    path = rank[:CORE]
    initial = current = screen["initial"]
    possible = screen["possible"]
    require(0 <= initial <= possible + 1e-10 and isfinite(possible), "Opportunity bounds")
    if arm != "uniform":
        require(isclose(possible, screen["errors"]["max_gain"], abs_tol=1e-10), "Mixed row weights")
    for marginal in screen["steps"]:
        require(stop(arm, n, len(path), initial, possible, current) is None, "Extra picks")
        require(len(marginal) == n and all(marginal[i] == 0 for i in path), "Duplicate gains")
        winner = extend(rank, path, marginal, price)
        current += marginal[winner]
        path.append(winner)
    require(
        path == screen["path"] and current == screen["covered"] and current <= possible + 1e-10,
        "Coverage path",
    )
    reason = stop(arm, n, len(path), initial, possible, current)
    require(reason and reason == screen["reason"], "Stopping rule")
    expected = sorted(rank[: len(path)] if arm == "same_size" else path)
    require(expected == p["shortlist"], "Screen changed")
    if arm != "same_size":
        require(isclose(current, screen["actual"], abs_tol=1e-10), "Selected coverage")
    actual = (
        screen["base_coverage"]
        if arm == "uniform"
        else 0.5 * (screen["base_coverage"] + screen["hard_coverage"])
    )
    require(isclose(actual, screen["actual"], abs_tol=1e-10), "Coverage components")
    return expected


def check_probe(arm, n, p, r, src):
    require(p["trials"] == n and 3 <= n <= len(src["ids"]), "Trial bounds")
    positions = check_screen(arm, n, p, r, src)
    path = p["detail"]["greedy"]
    require(
        len(path["trajectory"]) == min(n, 15) and set(path["trajectory"]) <= set(positions),
        "Pick outside shortlist",
    )
    size = path["best_size"]
    require(0 < size <= len(path["trajectory"]), "Invalid greedy prefix")
    counts = Counter(path["trajectory"][:size])
    require([[i, count / size] for i, count in sorted(counts.items())] == p["weights"], "Weights")
    unique = {src["ids"][i] for i in counts}
    refits = sum(src["refit"][name] for name in sorted(unique))
    require(p["members"] == len(unique) and p["post"] == p["refits"] == refits, "Full fits")
    repeat = r["preparation"] + fsum(r["times"][str(i)] for i in positions)
    require(p["repeat"] == repeat and p["search"] == src["times"][n - 1], "Measurement mismatch")
    require(
        0 < p["screening"] <= p["selection"]
        and isfinite(p["seconds"])
        and p["seconds"] == p["search"] + p["selection"] + refits + repeat,
        "Invalid total",
    )
    return set(positions)


def replay(table, old):
    require(all(table[f] == old[f] for f in ("key", "metric", "name", "budgets")), "Task changed")
    require(set(table["selected"]) == set(NEW) and len(table["records"]) == len(CASES), "Grid changed")
    counts = Counter()
    for r, src in zip(table["records"], old["records"], strict=True):
        require(
            all(r[f] == src[f] for f in ("job", "library", "input", "split", "splits", "split_seeds")),
            "Unpaired data",
        )
        require(len(r["losses"]) == len(src["ids"]) and all(map(isfinite, r["losses"])), "First holdout")
        used = set()
        require(set(r["probes"]) == set(NEW), "Missing probe")
        for arm, probes in r["probes"].items():
            for n, p in probes.items():
                used.update(check_probe(arm, int(n), p, r, src))
            counts["probes"] += len(probes)
        require(
            used == set(map(int, r["times"])) and min(r["times"].values()) > 0 and r["preparation"] > 0,
            "Unrequested refits",
        )
        screens = {a: r["probes"][a]["15"]["screen"] for a in NEW}
        require(
            all(v["pilot"] == screens["adaptive"]["pilot"] for v in screens.values()), "Inconsistent pilot"
        )
        require(screens["adaptive"]["path"] == screens["same_size"]["path"], "Different size control")
        times = src["repeat_times"]
        common = sorted(i for i in used if i < len(times))
        require(r["overlap"] == len(common), "Extra holdout overlap")
        counts["new_fits"] += 2 * len(used)
        counts["overlapping_fits"] += 2 * len(common)
        # The first archived trial includes both split preparations.
        counts["prior_overlap_seconds"] += fsum(times[i] - (times[i - 1] if i else 0) for i in common)
        counts["fresh_overlap_seconds"] += fsum(r["times"][str(i)] for i in common) + (
            r["preparation"] if 0 in used else 0
        )
    for arm, choice in table["selected"].items():
        probes = [r["probes"][arm] for r in table["records"]]
        durations = [project(src["times"], p["15"]) for src, p in zip(old["records"], probes, strict=True)]
        n = schedule(table["budgets"], durations, lambda i, k, probes=probes: clock(probes[i][str(k)]))
        times = [p[str(k)]["seconds"] for k, p in zip(n, probes, strict=True)]
        require(
            choice == {"trials": n, "seconds": times, "gap": gap(sum(times), sum(table["budgets"]))},
            "Replay mismatch",
        )
    return counts


def validate():
    require(
        json.loads((OUT / "methods.json").read_text()) == identity(), "Code or previous study has changed"
    )
    totals, counts = Counter(), Counter()
    gaps, individual = {}, []
    for table, old, short in zip(read_tables(), controls(), shortlist_tables(), strict=True):
        require(
            old["key"] == short["key"] and old["budgets"] == short["budgets"], "Different shortlist panel"
        )
        counts.update(replay(table, old))
        amounts = {
            a: sum(c["seconds"]) for a, c in (table["selected"] | old["selected"] | short["selected"]).items()
        }
        require(set(amounts) == set(ARMS), "Arm set")
        totals.update(amounts)
        gaps[table["key"]] = gap(max(amounts.values()), min(amounts.values()))
        individual.extend(
            gap(a, b) for a, b in zip(table["selected"]["adaptive"]["seconds"], table["budgets"], strict=True)
        )
    require(len(gaps) == 105, "Panel size")
    return {
        "sha256": fingerprint(FILES),
        "counts": dict(counts),
        "totals": dict(totals),
        "worst_task": max(gaps, key=gaps.get),
        "dataset_spread_max": max(gaps.values()),
        "over_5pct": [k for k, v in gaps.items() if v > 0.05],
        "pooled_spread": gap(max(totals.values()), min(totals.values())),
        "adaptive_individual_vs_stack": {
            "within_5pct": sum(v <= 0.05 for v in individual),
            "median": median(individual),
            "max": max(individual),
        },
    }


def main():
    if not (OUT / "lock.json").exists():
        with gzip.GzipFile(filename=PLANS, mode="wb", mtime=0, compresslevel=5) as f:
            for old in controls():
                table = json.loads(plan_path(old["key"]).read_text())
                f.write((json.dumps(table, separators=(",", ":"), allow_nan=False) + "\n").encode())
    data = validate()
    lock(OUT / "lock.json", data)
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
