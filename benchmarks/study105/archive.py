"""Reproduce the cost-only allocation and seal the measured prefixes before scoring."""

import csv
import gzip
import itertools
import json
from collections import Counter
from math import isclose, isfinite
from statistics import median

from . import ARMS, CASES, MULTI, OUT
from .allocate import clock, frozen, plan_path
from .collect import fingerprint, lock
from .schedule import gap, schedule

PLANS = OUT / "plans.jsonl.gz"
FILES = (PLANS, OUT / "inputs.json", OUT / "methods.json", OUT / "sources.csv")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sources():
    data = {}
    for panel in ("study69", "confirm"):
        with (OUT.parent / panel / "sources.csv").open(newline="", encoding="utf-8") as handle:
            for r in csv.DictReader(handle):
                require(r["key"] not in data, "Duplicate task")
                data[r["key"]] = {"panel": panel} | r
    return dict(sorted(data.items()))


def check_probe(p, arm, n, r):
    require(n == p["trials"] and 3 <= n <= len(r["times"]), "Invalid prefix")
    times = [p[f] for f in ("search", "selection", "repeat", "post")]
    require(all(t >= 0 and isfinite(t) for t in times) and sum(times) == p["seconds"], "Clock mismatch")
    require(p["repeat"] == (r["repeat_times"][n - 1] if arm in MULTI else 0), "Repeat cost")
    native = arm in ("stack", "blend")
    stack_members = len(p["detail"]["stack"]["learners"]) if native else 0
    if arm == "stack":
        require(not p["weights"] and p["members"] == stack_members and n == 15, "Stack mismatch")
        return
    require(r["times"][n - 1] == p["search"], "Wrong search time")
    weights = dict(p["weights"])
    require(
        len(weights) == len(p["weights"])
        and all(0 <= i < n and w > 0 for i, w in weights.items())
        and isclose(sum(weights.values()), 1, abs_tol=1e-10),
        "Invalid weights",
    )
    ids = {r["ids"][i] for i in weights}
    require(p["members"] == len(ids) + stack_members, "Member count")
    require(p["refits"] == sum(r["refit"][name] for name in sorted(ids)), "Refit cost")
    require(p["post"] > p["refits"] if native else p["post"] == p["refits"], "Final fit cost")
    details = p["detail"]
    if details["selected"] == "greedy":
        greedy = details["greedy"]
        counts = Counter(greedy["trajectory"][: greedy["best_size"]])
        require(weights == {i: count / greedy["best_size"] for i, count in counts.items()}, "Vote path")
    if details["selected"] == "single":
        require(weights == {details["single_trial"]: 1.0}, "Single choice")


def replay(table, meta):
    key, records, budgets = table["key"], table["records"], table["budgets"]
    require([key, table["name"], table["metric"]] == [meta[f] for f in ("key", "name", "metric")], "Task")
    require([tuple(r["job"]) for r in records] == [(key, *case) for case in CASES], "Case mismatch")
    require(set(table["selected"]) == set(ARMS), "Missing procedure")
    for r, budget in zip(records, budgets, strict=True):
        require(r["input"] == meta["input"] and r["split"] == meta[f"fold_{r['job'][1]}"], "Input changed")
        require(len(set(r["splits"])) == 2 and len(set(r["split_seeds"])) == 2, "Additional holdouts")
        require(set(r["ids"]) == set(r["refit"]) and min(r["refit"].values()) > 0, "Library")
        require(15 <= len(r["repeat_times"]) <= len(r["times"]) == len(r["ids"]) <= 144, "Trials")
        for t in (r["times"], r["repeat_times"]):
            require(t[0] > 0 and all(a < b for a, b in itertools.pairwise(t)), "Non-monotone clock")
        require(set(r["probes"]) == set(ARMS) and budget == r["probes"]["stack"]["15"]["seconds"], "Budget")
        a, b = [r["probes"][arm]["15"] for arm in ("original", "fast")]
        require(
            a["weights"] == b["weights"]
            and a["detail"]["greedy"]["trajectory"] == b["detail"]["greedy"]["trajectory"],
            "Greedy parity",
        )
        for arm, probes in r["probes"].items():
            for n, p in probes.items():
                check_probe(p, arm, int(n), r)
    for arm, choice in table["selected"].items():
        probes = [r["probes"][arm] for r in records]
        if arm == "stack":
            expected = [15] * len(records)
        else:
            costs = [
                [t + e for t, e in zip(r["times"], r["repeat_times"])] if arm in MULTI else r["times"]
                for r in records
            ]
            expected = schedule(
                budgets, costs, lambda i, n, probes=probes: clock(probes[i][str(n)]), blend=arm == "blend"
            )
        actual = [p[str(n)]["seconds"] for n, p in zip(expected, probes, strict=True)]
        require(
            choice["trials"] == expected
            and actual == choice["seconds"]
            and choice["gap"] == gap(sum(budgets), sum(actual)),
            f"Allocation mismatch {key} {arm}",
        )


def selected(table):
    for i, r in enumerate(table["records"]):
        for regime in ("trials", "time"):
            for arm in ARMS:
                n = 15 if regime == "trials" else table["selected"][arm]["trials"][i]
                yield r, regime, arm, table["budgets"][i], r["probes"][arm][str(n)]


def read_tables():
    with gzip.open(PLANS, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def validate():
    inventory = sources()
    inputs = json.loads((OUT / "inputs.json").read_text())
    hashes = inputs["study"] | inputs["hashes"]
    require(hashes == fingerprint(hashes), "Source or manifest changed")
    require(frozen() == json.loads((OUT / "methods.json").read_text()), "Changed training method")
    require(
        {k: [r[f] for f in ("input", "fold_0", "fold_5")] for k, r in inventory.items()} == inputs["inputs"]
        and len(inventory) == 105,
        "Panel mismatch",
    )
    costs = Counter()
    gaps, cases, counts = {}, [], Counter()
    for (key, meta), table in zip(inventory.items(), read_tables(), strict=True):
        replay(table, meta)
        amounts = {a: sum(s["seconds"]) for a, s in table["selected"].items()}
        costs.update(amounts)
        gaps[key] = gap(max(amounts.values()), min(amounts.values()))
        for i, r in enumerate(table["records"]):
            counts["library_trials"] += len(r["ids"])
            counts["full_refits"] += len(r["refit"])
            counts["additional_validation_fits"] += 2 * len(r["repeat_times"])
            counts["native_stack_fits"] += len(r["probes"]["blend"])
            counts["original_fast_equal_paths"] += 1
            cases.extend(
                gap(s["seconds"][i], table["budgets"][i])
                for a, s in table["selected"].items()
                if a != "stack"
            )
    return {
        "sha256": fingerprint(FILES),
        "counts": dict(counts),
        "time_totals": dict(costs),
        "dataset_spread_max": max(gaps.values()),
        "worst_task": max(gaps, key=gaps.get),
        "over_5pct": [k for k, v in gaps.items() if v > 0.05],
        "pooled_spread": gap(max(costs.values()), min(costs.values())),
        "per_case_vs_stack": {
            "count": len(cases),
            "within_5pct": sum(v <= 0.05 for v in cases),
            "median": median(cases),
            "p95": sorted(cases)[int(0.95 * len(cases))],
            "max": max(cases),
        },
    }


def main():
    if not (OUT / "lock.json").exists():
        data = sources()
        with (OUT / "sources.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(
                f, lineterminator="\n", fieldnames=list(dict.fromkeys(k for r in data.values() for k in r))
            )
            w.writeheader()
            w.writerows(data.values())
        with gzip.GzipFile(filename=PLANS, mode="wb", mtime=0, compresslevel=5) as f:
            for k in data:
                row = json.loads(plan_path(k).read_text())
                f.write((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode())
    data = validate()
    lock(OUT / "lock.json", data)
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
