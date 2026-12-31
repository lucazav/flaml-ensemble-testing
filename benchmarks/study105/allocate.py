"""Measure validation and selection for every arm before unlocking outer test scores."""

import argparse
import gc
import json
import random
import traceback
import warnings
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np

from ..run import _digest, _write_json
from . import ARMS, CACHE, CASES, MULTI, OUT
from .collect import (
    PANEL,
    fingerprint,
    load_all,
    lock,
    path,
    pool_map,
    read,
    same_dispatch,
    store,
    train_stack,
    training,
)
from .repeat import repeat_blocks
from .schedule import gap, schedule
from .selection import select


def frozen():
    paths = [
        Path("benchmarks/study105") / name
        for name in (
            "__init__.py",
            "collect.py",
            "PROTOCOL.md",
            "allocate.py",
            "schedule.py",
            "selection.py",
            "repeat.py",
        )
    ]
    return {"inputs": _digest(json.loads((OUT / "inputs.json").read_text())), "hashes": fingerprint(paths)}


def more_validation(job, row):
    key, fold, seed = job
    if not path(job, "repeat").exists():
        meta, x, y, _ = training(PANEL[key], fold)
        extra = repeat_blocks(x, y, meta["metric"], row["library"]["trace"], seed, row["stack"]["seconds"])
        store(job, extra, "repeat")
    return read(job, "repeat")


def native(job, row, n):
    if n == 15:
        return row["stack"]
    target = (*job, n)
    if not path(target, "extra-stack").exists():
        key, fold, seed = job
        result = train_stack(*training(PANEL[key], fold), seed, n)
        if not same_dispatch(row["library"], result):
            raise ValueError(f"Different stack prefix {job}, {n}")
        store(target, result, "extra-stack")
    return read(target, "extra-stack")


def clock(record):
    return record["seconds"], record["selection"], record["post"]


def measure(row, extra, arm, n):
    lib = row["library"]
    native_fit = native(row["job"], row, n) if arm in ("stack", "blend") else None
    post, repeat, selection, refits = 0.0, 0.0, 0.0, 0.0
    detail, weights = {}, []
    members = 0
    search = lib["times"][n - 1]
    if native_fit is not None:
        post = native_fit["seconds"] - native_fit["search"]
        if arm == "stack":
            search = native_fit["search"]
        members = len(native_fit["detail"]["learners"])
        detail["stack"] = native_fit["detail"] | {"warnings": native_fit["warnings"]}
    if arm != "stack":
        started = perf_counter()
        blocks = [(lib["validation"][:n], lib["y"], lib["losses"][:n])]
        if arm in MULTI:
            repeat = extra["times"][n - 1]
            blocks.extend((pred[:n], y, losses[:n]) for pred, y, losses in extra["blocks"])
        dense, diagnostics = select("fast" if arm == "blend" else arm, row["metric"], blocks)
        weights = [[int(i), float(dense[i])] for i in np.flatnonzero(dense)]
        ids = sorted({lib["ids"][i] for i, _ in weights})
        selection = perf_counter() - started
        if not np.isfinite(dense).all() or dense.min() < 0 or abs(sum(dense) - 1) > 1e-10:
            raise ValueError("Invalid selected weights")
        detail.update(diagnostics)
        members += len(ids)
        refits = sum(lib["refit"][name] for name in ids)
        post += refits
    seconds = search + selection + post + repeat
    return {
        "trials": n,
        "search": search,
        "selection": selection,
        "repeat": repeat,
        "post": post,
        "refits": refits,
        "seconds": seconds,
        "members": members,
        "weights": weights,
        "detail": detail,
    }


def costs(lib, extra, arm):
    if arm in MULTI:
        return [s + t for s, t in zip(lib["times"], extra["times"])]
    return lib["times"]


def timing(key):
    jobs = [(key, *case) for case in CASES]
    rows = [read(job) for job in jobs]
    extras = [more_validation(job, row) for job, row in zip(jobs, rows, strict=True)]
    budgets = [r["stack"]["seconds"] for r in rows]
    records = []
    for job, row, extra in zip(jobs, rows, extras, strict=True):
        lib = row["library"]
        if row["job"] != job or not same_dispatch(lib, row["stack"]):
            raise ValueError("Unpaired common library")
        records.append(
            {
                "job": job,
                "input": row["input"],
                "split": row["split"],
                "splits": extra["splits"],
                "split_seeds": extra["split_seeds"],
                "library": _digest(lib["trace"]),
                "starts": _digest(lib["trace"][:3]),
                "ids": lib["ids"],
                "refit": lib["refit"],
                "times": lib["times"],
                "repeat_times": extra["times"],
                "probes": {},
            }
        )
    order = list(ARMS)
    # For nonbinary problems the two procedures are mathematically identical.
    # Reuse the same measured path so timing noise cannot change the comparison.
    if rows[0]["metric"] != "roc_auc":
        order.remove("metric")
    random.Random(key).shuffle(order)
    selected = {}
    for arm in order:
        probe_tables = [record["probes"].setdefault(arm, {}) for record in records]

        def probe(i, n, arm=arm, probe_tables=probe_tables):
            result = measure(rows[i], extras[i], arm, n)
            probe_tables[i][str(n)] = result
            return clock(result)

        if arm == "stack":
            for i in range(len(jobs)):
                probe(i, 15)
            counts = [15] * 6
        else:
            durations = [costs(r["library"], extra, arm) for r, extra in zip(rows, extras, strict=True)]
            counts = schedule(budgets, durations, probe, blend=arm == "blend")
        actual = [p[str(n)]["seconds"] for n, p in zip(counts, probe_tables, strict=True)]
        selected[arm] = {"trials": counts, "seconds": actual, "gap": gap(sum(actual), sum(budgets))}
    if "metric" not in selected:
        selected["metric"] = deepcopy(selected["continuous"])
        for record in records:
            probes = record["probes"]
            probes["metric"] = deepcopy(probes["continuous"])
            for p in probes["metric"].values():
                p["detail"]["arm"] = "metric"
    for record in records:
        a, b = [record["probes"][arm]["15"] for arm in ("original", "fast")]
        if (
            a["weights"] != b["weights"]
            or a["detail"]["greedy"]["trajectory"] != b["detail"]["greedy"]["trajectory"]
        ):
            raise ValueError(f"Selector disagreement in {record['job']}")
    return {
        "key": key,
        "metric": rows[0]["metric"],
        "name": rows[0]["name"],
        "budgets": budgets,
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
    except Exception:  # noqa: BLE001 - record every failure and fail the whole run at the end.
        return key, traceback.format_exc(), 0
    finally:
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keys", nargs="+")
    args = parser.parse_args()
    warnings.simplefilter("ignore", UserWarning)
    lock(OUT / "methods.json", frozen())
    lock(CACHE / "methods.json", frozen())
    PANEL.update(load_all())
    keys = args.keys or sorted(PANEL, key=lambda k: -PANEL[k][1].size)
    pool_map(work, keys)


if __name__ == "__main__":
    main()
