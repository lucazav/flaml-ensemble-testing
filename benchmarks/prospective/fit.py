"""Measure fresh training fits, schedule with clocks alone and cache unscored predictions."""

import gc
import random
import traceback
import warnings
from copy import deepcopy
from time import perf_counter

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..adaptive.allocate import measure as adaptive
from ..adaptive.allocate import project
from ..improvements.pilot import prediction_digest
from ..run import _digest, _stack_metadata, _write_json
from ..shortlist.replay import Replay
from ..specialists.collect import AuditSearch, settings
from ..study105 import collect
from ..study105.allocate import clock, measure
from ..study105.archive import require
from ..study105.schedule import gap, schedule
from ..study105.score import vote
from . import CACHE, CASES, arms
from .panel import FROZEN, load, read

LIBRARY = (CACHE / "library").resolve()
SCALED = (CACHE / "scaled").resolve()


def fit_scaled(meta, x, y, xt, seed, n):
    args = settings(meta["kind"], seed, 3, n)
    final = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    args.update(
        eval_method="holdout",
        n_splits=3,
        metric=meta["metric"],
        ensemble={"n_jobs": 1, "final_estimator": final},
    )
    model = AuditSearch()
    model.initial = deepcopy(args["starting_points"])
    model.prefix, model.trace = 3, []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.clock = perf_counter()
        model.fit(x, y, **args)
        elapsed = perf_counter() - model.clock
    require(n == model.modelcount == len(model.trace), "Incomplete scaled stack")
    scaler, logistic = model.model.final_estimator_
    require(
        isinstance(scaler, StandardScaler)
        and isinstance(logistic, LogisticRegression)
        and logistic.max_iter == 2000,
        "Stack final estimator changed",
    )
    return {
        "trace": model.trace,
        "seconds": elapsed,
        "search": model.search_seconds,
        "warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught),
        "detail": _stack_metadata(model) | {"meta_iterations": int(logistic.n_iter_.max())},
        "pred": np.asarray(model.predict_proba(xt), dtype=float),
    }


def scaled(row, n):
    key, fold, seed = row["job"]
    token = (*row["job"], n)
    if not collect.path(token, SCALED).exists():
        result = fit_scaled(*collect.training(collect.PANEL[key], fold), seed, n)
        require(collect.same_dispatch(row["library"], result), f"Scaled dispatch changed for {token}")
        collect.store(token, result, SCALED)
    result = collect.read(token, SCALED)
    require(collect.same_dispatch(row["library"], result) and len(result["trace"]) == n, "Scaled prefix")
    return result


def library(job):
    if not collect.path(job, LIBRARY).exists():
        collect.store(job, collect.measure(job), LIBRARY)
    row = collect.read(job, LIBRARY)
    require(row["job"] == job and collect.same_dispatch(row["library"], row["stack"]), "Common prefix")
    return row


def probe_fit(row, replay, arm, n):
    lib = row["library"]
    if arm == "adaptive":
        return adaptive(arm, n, row["metric"], lib, replay)
    if arm == "scaled":
        fit = scaled(row, n)
        return {
            "trials": n,
            "seconds": fit["seconds"],
            "search": fit["search"],
            "post": fit["seconds"] - fit["search"],
            "refits": 0.0,
            "selection": 0.0,
            "repeat": 0.0,
            "members": len(fit["detail"]["learners"]),
            "weights": [],
            "detail": {"selected": arm, "stack": fit["detail"] | {"warnings": fit["warnings"]}},
        }
    extra = None
    if arm == "repeated":
        blocks, seconds = replay.get(range(n))
        extra = {"blocks": blocks, "times": {n - 1: seconds}}
    result = measure(row, extra, arm, n)
    # Use the same addition order as the shared clock verifier.
    result["seconds"] = sum([result[k] for k in ("search", "selection", "repeat", "post")])
    return result


def projected(arm, times, fixed):
    if arm == "adaptive":
        return project(times, fixed)
    if arm == "repeated":
        return [s + fixed["repeat"] * i / 15 for i, s in enumerate(times, 1)]
    return times


def allocate(arm, budgets, records, run):
    """The scheduling callback can only see timings. A replay uses the same interface."""

    def probe(i, n):
        probes = records[i]["probes"].setdefault(arm, {})
        if str(n) not in probes:
            require(run is not None, "Missing elapsed time")
            probes[str(n)] = run(i, arm, n)
        return clock(probes[str(n)])

    costs = []
    for i, r in enumerate(records):
        probe(i, 15)
        costs.append(projected(arm, r["times"], r["probes"][arm]["15"]))
    counts = [15] * len(records) if arm == "stack" else schedule(budgets, costs, probe)
    seconds = [probe(i, n)[0] for i, n in enumerate(counts)]
    return {"trials": counts, "seconds": seconds, "gap": gap(sum(budgets), sum(seconds))}


def choices(table):
    for i, r in enumerate(table["records"]):
        for regime in ("trials", "time"):
            for arm in arms(table["metric"]):
                n = 15 if regime == "trials" else table["selected"][arm]["trials"][i]
                yield i, r, regime, arm, r["probes"][arm][str(n)]


def plan(key):
    rows = [library((key, *case)) for case in CASES]
    budgets = [r["stack"]["seconds"] for r in rows]
    records, replays = [], []
    for row in rows:
        _, fold, seed = row["job"]
        _meta, x, y, _ = collect.training(collect.PANEL[key], fold)
        lib = row["library"]
        replay = Replay(x, y, row["metric"], lib["trace"], seed)
        replays.append(replay)
        records.append(
            {
                "job": row["job"],
                "input": row["input"],
                "split": row["split"],
                "splits": replay.splits,
                "split_seeds": replay.split_seeds,
                "preparation": replay.preparation,
                "additional": replay.times,
                "library": _digest(lib["trace"]),
                "trace": lib["trace"],
                **{name: lib[name] for name in ("ids", "refit", "times", "losses")},
                "probes": {},
            }
        )
    order = list(arms(rows[0]["metric"]))
    random.Random(key).shuffle(order)
    selected = {}
    for arm in order:
        selected[arm] = allocate(
            arm, budgets, records, lambda i, method, n: probe_fit(rows[i], replays[i], method, n)
        )
    table = {
        "key": key,
        "name": rows[0]["name"],
        "metric": rows[0]["metric"],
        "budgets": budgets,
        "records": records,
        "selected": selected,
    }
    arrays = {}
    for i, _, _, arm, probe in choices(table):
        if arm == "stack":
            pred = rows[i]["stack"]["pred"]
        elif arm == "scaled":
            pred = scaled(rows[i], probe["trials"])["pred"]
        else:
            pred = vote(rows[i]["library"], probe)
        token = prediction_digest(pred)
        probe["prediction"] = token
        arrays[token] = pred
    np.savez_compressed(CACHE / "plans" / f"{key}.npz", **arrays)
    return table


def work(key):
    path = CACHE / "plans" / f"{key}.json"
    if path.exists():
        return key, "cached", 0
    try:
        table = plan(key)
        _write_json(path, table)
        return key, "ok", round(100 * max(a["gap"] for a in table["selected"].values()), 3)
    except Exception:  # noqa: BLE001 - pool_map fails the run after reporting each failed task.
        return key, traceback.format_exc(), 0
    finally:
        gc.collect()


def main():
    warnings.simplefilter("ignore", UserWarning)
    collect.PANEL.update(load())
    collect.lock(CACHE / "identity.json", {"inputs": _digest(read(FROZEN))})
    (CACHE / "plans").mkdir(exist_ok=True)
    keys = sorted(collect.PANEL, key=lambda k: -collect.PANEL[k][1].size)
    collect.pool_map(work, keys)


if __name__ == "__main__":
    main()
