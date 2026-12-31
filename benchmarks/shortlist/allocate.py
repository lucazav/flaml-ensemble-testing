"""Measure validation restricted to promising candidates on frozen FLAML search prefixes."""

import argparse
import gc
import json
import random
import traceback
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np

from ..run import _digest, _write_json
from ..study105 import CACHE as OLD_CACHE
from ..study105 import OUT as OLD
from ..study105.allocate import clock
from ..study105.archive import FILES, read_tables, require
from ..study105.collect import (
    PANEL,
    fingerprint,
    load_all,
    lock,
    pool_map,
    read,
    same_dispatch,
    signature,
    training,
)
from ..study105.schedule import gap, schedule
from ..study105.selection import select
from . import CACHE, CASES, NEW, OUT
from .replay import Replay
from .select import SHORTLIST_SIZES, choose, shortlist

OLD_TABLES = {}


def identity():
    files = [
        Path("benchmarks/shortlist") / p
        for p in ("__init__.py", "PROTOCOL.md", "allocate.py", "select.py", "replay.py")
    ]
    files.extend([*FILES, OLD / "lock.json", OLD / "audit.json", *Path("benchmarks/study105").glob("*.py")])
    return {"fingerprints": fingerprint(files), "study": "shortlist", "workers": 4}


def check_inputs():
    inputs = json.loads((OLD / "inputs.json").read_text())
    require(all(v == inputs[k] for k, v in signature().items()), "Environment mismatch")
    require(
        _digest(inputs) == json.loads((OLD_CACHE / "identity.json").read_text())["id"], "Wrong search cache"
    )
    require(
        fingerprint(FILES) == json.loads((OLD / "lock.json").read_text())["sha256"], "Prior plans changed"
    )
    require(
        json.loads((OLD / "methods.json").read_text())
        == json.loads((OLD_CACHE / "methods.json").read_text()),
        "Wrong prior cache",
    )


def project(times, arm, repeat):
    """Use the first measurement to guide probes. No projected time enters a scored row."""
    size = SHORTLIST_SIZES[arm]
    return [t + repeat * min(i, size) / size for i, t in enumerate(times, 1)]


def initial(lib, n):
    return lib["validation"][:n], lib["y"], lib["losses"][:n]


def measure(arm, n, metric, lib, replay):
    started = perf_counter()
    block = initial(lib, n)
    indices = shortlist(arm, metric, block)
    base = (block[0][indices], block[1], np.asarray(block[2])[indices])
    screening = perf_counter() - started
    extra, repeat = ([], 0.0) if arm == "screen5" else replay.get(indices)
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
    }


def prepare(meta, rec):
    job = tuple(rec["job"])
    key, fold, seed = job
    row = read(job)
    lib = row["library"]
    require(
        job == row["job"]
        and row["input"] == rec["input"]
        and row["split"] == rec["split"]
        and row["metric"] == meta["metric"]
        and _digest(lib["trace"]) == rec["library"]
        and all(lib[f] == rec[f] for f in ("ids", "refit", "times"))
        and same_dispatch(lib, row["stack"]),
        f"Search differs for {job}",
    )
    _, x, y, _ = training(PANEL[key], fold)
    replay = Replay(x, y, meta["metric"], lib["trace"], seed)
    data = {f: rec[f] for f in ("job", "input", "split", "library")}
    data.update(
        splits=replay.splits,
        split_seeds=replay.split_seeds,
        preparation=replay.preparation,
        losses=lib["losses"],
        probes={},
    )
    # Isolate test predictions and native outputs from the selectors.
    return {f: lib[f] for f in ("times", "losses", "validation", "y", "ids", "refit")}, replay, data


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
            durations.append(project(lib["times"], arm, probes[i]["15"]["repeat"]))
        counts = schedule(budgets, durations, probe)
        actual = [p[str(n)]["seconds"] for n, p in zip(counts, probes, strict=True)]
        selected[arm] = {"trials": counts, "seconds": actual, "gap": gap(sum(actual), sum(budgets))}
    for r, lib, replay in zip(records, libs, replays, strict=True):
        extra = read(tuple(r["job"]), "repeat")
        r["overlap"] = replay.verify(extra)
        r["times"] = replay.times
        # Independently reproduce the first vote for the public shortlist audit.
        for n, p in r["probes"]["vote5"].items():
            w, _ = select("fast", old["metric"], [initial(lib, int(n))])
            p["first_vote"] = w.tolist()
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
    PANEL.update(load_all())
    OLD_TABLES.update({r["key"]: r for r in read_tables()})
    require(set(OLD_TABLES) == set(PANEL) and len(PANEL) == 105, "Panel changed")
    lock(OUT / "methods.json", identity())
    lock(CACHE / "methods.json", identity())
    keys = args.keys or sorted(PANEL, key=lambda k: -PANEL[k][1].size)
    pool_map(work, keys)


if __name__ == "__main__":
    main()
