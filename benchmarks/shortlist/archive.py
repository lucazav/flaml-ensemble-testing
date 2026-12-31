"""Audit decision rules, replay temporal allocations and seal the schedules before scoring."""

import gzip
import json
from collections import Counter
from math import fsum, isclose, isfinite
from statistics import median

from ..study105.allocate import clock
from ..study105.archive import read_tables as controls
from ..study105.archive import require
from ..study105.collect import fingerprint, lock
from ..study105.schedule import gap, schedule
from . import ARMS, CASES, NEW, OUT
from .allocate import identity, plan_path, project
from .select import SHORTLIST_SIZES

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


def check_probe(arm, n, p, r, src):
    require(p["trials"] == n and 3 <= n <= len(src["ids"]), "Trial bounds")
    losses = r["losses"]
    weight = p["first_vote"] if arm == "vote5" else [0] * n
    require(
        len(weight) == n and (arm != "vote5" or (min(weight) >= 0 and isclose(sum(weight), 1))),
        "Initial vote",
    )
    order = sorted(range(n), key=lambda j: (-weight[j], losses[j], j))
    positions = sorted(order[: SHORTLIST_SIZES[arm]])
    require(positions == p["shortlist"], "Screen changed")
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
    repeat = 0.0 if arm == "screen5" else r["preparation"] + fsum(r["times"][str(i)] for i in positions)
    require(p["repeat"] == repeat and p["search"] == src["times"][n - 1], "Measurement mismatch")
    require(
        0 < p["screening"] <= p["selection"]
        and isfinite(p["seconds"])
        and p["seconds"] == p["search"] + p["selection"] + refits + repeat,
        "Invalid total",
    )
    return set(positions) if arm != "screen5" else set()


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
        durations = [
            project(src["times"], arm, p["15"]["repeat"])
            for src, p in zip(old["records"], probes, strict=True)
        ]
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
    for table, old in zip(read_tables(), controls(), strict=True):
        counts.update(replay(table, old))
        amounts = {a: sum(c["seconds"]) for a, c in (table["selected"] | old["selected"]).items()}
        require(set(amounts) == set(ARMS), "Arm set")
        totals.update(amounts)
        gaps[table["key"]] = gap(max(amounts.values()), min(amounts.values()))
        individual.extend(
            gap(a, b) for a, b in zip(table["selected"]["top5"]["seconds"], table["budgets"], strict=True)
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
        "top5_individual_vs_stack": {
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
