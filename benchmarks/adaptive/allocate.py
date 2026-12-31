"""Measure screening, repeated validation and refit costs on unchanged FLAML histories."""

import argparse
import gc
import json
import random
import traceback
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np

from ..run import _write_json
from ..shortlist import OUT as SHORT
from ..shortlist.allocate import check_inputs, initial, prepare
from ..shortlist.archive import FILES as SHORT_FILES
from ..shortlist.select import choose
from ..study105 import OUT as OLD
from ..study105.allocate import clock
from ..study105.archive import FILES, read_tables, require
from ..study105.collect import PANEL, fingerprint, load_all, lock, pool_map, read
from ..study105.schedule import gap, schedule
from . import CACHE, CASES, NEW, OUT
from .select import shortlist

OLD_TABLES = {}


def identity():
    files = [
        Path("benchmarks/adaptive") / p
        for p in ("__init__.py", "PROTOCOL.md", "allocate.py", "select.py", "errors.py")
    ]
    files.extend(
        [
            *FILES,
            *SHORT_FILES,
            OLD / "lock.json",
            OLD / "audit.json",
            SHORT / "lock.json",
            SHORT / "audit.json",
        ]
    )
    for folder in ("shortlist", "study105"):
        files.extend(Path("benchmarks", folder).glob("*.py"))
    return {"fingerprints": fingerprint(files), "study": "adaptive", "workers": 4}


def project(times, fixed):
    """Use a measured 15-trial reference to suggest complete prefixes for timing."""
    size = len(fixed["shortlist"])
    return [t + fixed["repeat"] * min(i, size) / size for i, t in enumerate(times, 1)]


def measure(arm, n, metric, lib, replay):
    started = perf_counter()
    block = initial(lib, n)
    indices, screen = shortlist(arm, metric, block, lib["times"][:n])
    base = (block[0][indices], block[1], np.asarray(block[2])[indices])
    screening = perf_counter() - started
    extra, repeat = replay.get(indices)
    started = perf_counter()
    weights, detail = choose(metric, [base, *extra], indices, iterations=min(n, 15))
    picks = [[i, float(w)] for i, w in zip(indices, weights, strict=True) if w > 0]
    ids = sorted({lib["ids"][i] for i, _ in picks})
    selection = screening + (perf_counter() - started)
    require(len(ids) > 0 and np.isclose(weights.sum(), 1.0) and weights.min() >= 0, "Invalid weights")
    refits = sum(lib["refit"][name] for name in ids)
    search = lib["times"][n - 1]
    return {
        "trials": n,
        "search": search,
        "selection": selection,
        "screening": screening,
        "repeat": repeat,
        "post": refits,
        "refits": refits,
        "seconds": search + selection + refits + repeat,
        "members": len(ids),
        "weights": picks,
        "detail": detail,
        "shortlist": indices,
        "screen": screen,
    }


def timing(key):
    old = OLD_TABLES[key]
    meta = PANEL[key][0]
    require([tuple(r["job"]) for r in old["records"]] == [(key, *case) for case in CASES], "Case order")
    libs, replays, records = zip(*(prepare(meta, rec) for rec in old["records"]), strict=True)
    budgets = old["budgets"]
    order = list(NEW)
    random.Random(key).shuffle(order)
    selected = {}
    for arm in order:
        probes = [r["probes"].setdefault(arm, {}) for r in records]

        def probe(i, n, arm=arm, probes=probes):
            if str(n) not in probes[i]:
                probes[i][str(n)] = measure(arm, n, old["metric"], libs[i], replays[i])
            return clock(probes[i][str(n)])

        durations = []
        for i, lib in enumerate(libs):
            probe(i, 15)
            durations.append(project(lib["times"], probes[i]["15"]))
        counts = schedule(budgets, durations, probe)
        actual = [p[str(n)]["seconds"] for n, p in zip(counts, probes, strict=True)]
        selected[arm] = {"trials": counts, "seconds": actual, "gap": gap(sum(actual), sum(budgets))}
    for r, replay in zip(records, replays, strict=True):
        extra = read(tuple(r["job"]), "repeat")
        r["overlap"] = replay.verify(extra)
        r["times"] = replay.times
    return {k: old[k] for k in ("key", "metric", "name", "budgets")} | {
        "records": records,
        "selected": selected,
    }


def plan_path(key):
    return CACHE / "plans" / f"{key}.json"


def work(key):
    if plan_path(key).exists():
        return key, "cached", 0
    try:
        table = timing(key)
        _write_json(plan_path(key), table)
        worst = max(p["gap"] for p in table["selected"].values())
        return key, "ok", round(100 * worst, 3)
    except Exception:  # noqa: BLE001 - record all traces and fail the run if any case failed.
        return key, traceback.format_exc(), 0
    finally:
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keys", nargs="+")
    args = parser.parse_args()
    warnings.simplefilter("ignore", UserWarning)
    check_inputs()
    require(
        fingerprint(SHORT_FILES) == json.loads((SHORT / "lock.json").read_text())["sha256"],
        "Prior plans changed",
    )
    PANEL.update(load_all())
    OLD_TABLES.update({r["key"]: r for r in read_tables()})
    require(set(OLD_TABLES) == set(PANEL) and len(PANEL) == 105, "Panel changed")
    lock(OUT / "methods.json", identity())
    lock(CACHE / "methods.json", identity())
    keys = args.keys or sorted(PANEL, key=lambda k: -PANEL[k][1].size)
    pool_map(work, keys)


if __name__ == "__main__":
    main()
