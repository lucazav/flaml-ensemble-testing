"""A separate all-method time allowance for the two minimum-trial misses."""

import argparse
import json
import multiprocessing as mp
import warnings

from threadpoolctl import threadpool_limits

from ..run import _digest
from ..specialists.collect import load_panel
from . import collect
from .archive import lines, raw_id, reconstruct, write_csv, write_lines
from .audit import _raw
from .collect import CASES, OUT, arms, manifest
from .schedule import Clock, match
from .stats import _comparisons, _dataset_pairs, _group_runs

KEYS = ("b11", "m20")
LIMIT = 30
EXTRA = OUT / "supplement"
KNOWN = {}


def estimate(job):
    key, arm = job
    data = {}

    def one(i, n, method=arm):
        fold, seed = CASES[i]
        if (key, method, fold, seed, n) in KNOWN:
            return KNOWN[key, method, fold, seed, n]
        if fold not in data:
            data[fold] = collect.data_for(key, fold)
        return collect.measure((key, fold, seed, method, n), data[fold])

    budgets = [one(i, LIMIT, "stack")["seconds"] for i in range(6)]
    initial = [Clock.from_row(one(i, 15)) for i in range(6)]
    counts, probes = match(arm, budgets, initial, lambda i, n: Clock.from_row(one(i, n)))
    return {"key": key, "arm": arm, "counts": counts, "probes": probes}


def anchor(job):
    key, fold, _seed = job
    return collect.measure((*job, "stack", LIMIT), collect.data_for(key, fold))


def train(info):
    warnings.simplefilter("ignore", UserWarning)
    original = collect.configure()
    if original.name != _digest(json.loads((OUT / "environment.json").read_bytes())):
        raise RuntimeError("The study fitting environment changed.")
    collect.STORAGE = collect.ROOT / "supplement" / original.name
    collect.STORAGE.mkdir(exist_ok=True, parents=True)
    data = load_panel("dev")
    collect.PANEL.update({k: data[k] for k in KEYS})
    KNOWN.update({raw_id(r): r for r in lines(OUT / "probes.jsonl.gz") if r["key"] in KEYS})
    with threadpool_limits(limits=1), mp.get_context("fork").Pool(4) as pool:
        pool.map(anchor, [(k, *case) for k in KEYS for case in CASES])
        plans = pool.map(estimate, [(k, a) for k in KEYS for a in arms(info[k]["metric"]) if a != "stack"], 1)
    extra = [json.loads(p.read_bytes()) for p in sorted(collect.STORAGE.glob("*/*.json"))]
    EXTRA.mkdir(parents=True, exist_ok=True)
    write_lines(EXTRA / "probes.jsonl.gz", extra)
    write_lines(EXTRA / "schedule.jsonl.gz", plans)


def resolve(primary, extras, plans, info, version):
    index = {raw_id(r): r for r in primary}
    support = {(k, *case, a) for k in KEYS for case in CASES for a in arms(info[k]["metric"])}
    remaining = set()
    for r in extras:
        _raw(r, info, version, support, stack_limit=LIMIT)
        k = raw_id(r)
        if k in index:
            raise ValueError(f"Repeated measurement {k}")
        index[k] = r
        remaining.add(k)
    scheduled = {(p["key"], p["arm"]): p for p in plans}
    if set(scheduled) != {(k, a) for k, _, _, a in support if a != "stack"} or len(scheduled) != len(plans):
        raise ValueError("Unexpected supplemental schedules")
    output = []
    for key in KEYS:

        def measurement(arm, i, n, task=key):
            identity = (task, arm, *CASES[i], n)
            remaining.discard(identity)
            return index[identity]

        budgets = [measurement("stack", i, LIMIT)["seconds"] for i in range(6)]
        for arm in arms(info[key]["metric"]):
            if arm == "stack":
                counts = [LIMIT] * 6
            else:
                plan = scheduled[key, arm]

                def one(i, n, get=measurement, method=arm):
                    return Clock.from_row(get(method, i, n))

                counts, probes = match(arm, budgets, [one(i, 15) for i in range(6)], one)
                if list(counts) != plan["counts"] or probes != plan["probes"]:
                    raise ValueError(f"Allocation mismatch for {key} {arm}")
            for i, n in enumerate(counts):
                output.append(measurement(arm, i, n) | {"regime": "time", "budget": budgets[i]})
    if remaining:
        raise ValueError(f"Unused measurements {remaining}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    info = manifest()
    if args.train:
        train(info)
    version = _digest(json.loads((OUT / "environment.json").read_bytes()))
    primary = lines(OUT / "probes.jsonl.gz")
    original = reconstruct(primary, lines(OUT / "schedule.jsonl.gz"), info)
    extras = lines(EXTRA / "probes.jsonl.gz")
    replacement = resolve(primary, extras, lines(EXTRA / "schedule.jsonl.gz"), info, version)
    rows = [r for r in original if r["key"] not in KEYS and r["regime"] == "time"] + replacement
    if len(rows) != 4278:
        raise ValueError("Supplemental panel incomplete")
    columns = [
        "arm",
        "key",
        "fold",
        "seed",
        "metric",
        "name",
        "trials",
        "score",
        "seconds",
        "budget",
        "members",
        "warnings",
    ]
    write_csv(EXTRA / "replacement.csv", [{k: r[k] for k in columns} for r in replacement])
    pairs, _ = _dataset_pairs(*_group_runs(rows))
    results = [
        r for r in _comparisons(pairs) if r["scope"] == "all" and r["cohort"] == "matched_time_exploratory"
    ]
    columns = [
        "arm",
        "comparator",
        "eligible_tasks",
        "tasks",
        "wins",
        "ties",
        "losses",
        "pooled_time_spread",
        "aggregate_time_matched",
    ]
    write_csv(EXTRA / "comparisons.csv", [{k: r[k] for k in columns} for r in results])
    misses = [(r["key"], r["arm"], r["comparator"]) for r in pairs if not r["matched_time"]]
    print(len(extras), "extra fits", len(replacement), "replacement rows", len(rows), "total rows")
    print(
        "Misses",
        misses,
        "max spread",
        max(r["time_spread"] for r in pairs),
        "maximum pooled spread",
        max(r["pooled_time_spread"] for r in results),
    )


if __name__ == "__main__":
    main()
