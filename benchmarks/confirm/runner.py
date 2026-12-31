"""Fit without test labels, replay the timing-only allocation, then unlock scoring."""

import argparse
import gc
import gzip
import json
import multiprocessing as mp
import random
import traceback
import warnings
from copy import deepcopy
from time import perf_counter

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from flaml_ensemble import CaruanaAutoML, EnsembleOptions

from ..improvements.pilot import prediction_digest
from ..portfolio_run import _score_predictions
from ..run import _digest, _stack_metadata, _write_json
from ..specialists.collect import AuditSearch, settings
from ..study69.collect import CASES
from ..study69.schedule import Clock, match
from .panel import CACHE, LOCK, OUT, load, persist, read, sha

ARMS = ("fast", "stack", "scaled")
SCHEDULE = OUT / "schedule.json"
PROBES = OUT / "probes.jsonl.gz"
PANEL = {}
STORAGE = None


def fit(arm, n, meta, x, y, x_test, seed):
    """Use the same holdout search settings and timing boundary as study69.fit."""
    if arm not in ARMS or not 3 <= n <= 96:
        raise ValueError("Invalid arm or budget")
    params = settings(meta["kind"], seed, 3, n)
    params.update(eval_method="holdout", n_splits=3, metric=meta["metric"])
    native = arm != "fast"
    if native:
        model = AuditSearch()
        model.initial = deepcopy(params["starting_points"])
        model.prefix = 3
        model.trace = []
        params["ensemble"] = {"n_jobs": 1}
        if arm == "scaled":
            params["ensemble"]["final_estimator"] = make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=2000)
            )
    else:
        params.pop("starting_points")
        model = CaruanaAutoML(
            portfolio="cost-three", options=EnsembleOptions(accelerated=True, early_exit=True)
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        started = perf_counter()
        if native:
            model.clock = started
        model.fit(x, y, **params)
        seconds = perf_counter() - started

    if native:
        trials = model.modelcount
        dispatch = [(name, config) for name, config, _ in model.trace]
        starts = dispatch[:3]
        search, selection = model.search_seconds, 0.0
        detail = _stack_metadata(model)
        members = len(detail["learners"])
        final = model.model.final_estimator_
        if arm == "scaled":
            scale, final = final
            if not isinstance(scale, StandardScaler) or final.max_iter != 2000:
                raise RuntimeError("Unexpected final pipeline")
        if not isinstance(final, LogisticRegression):
            raise RuntimeError("Unexpected classification stack")
        detail.update(iterations=int(final.n_iter_.max()), max_iter=final.max_iter)
    else:
        trials = model.n_trials_
        starts = [(event["learner"], event["dispatched"]) for event in model.start_trials_]
        trace = model.diagnostics_.get("guidance")
        dispatch = None if trace is None else [(e["learner"], e["dispatched"]) for e in trace]
        search, selection = model.search_seconds_, model.selection_seconds_
        members = len({id(e) for e in model.automl_.vote.estimators})
        detail = {
            "selector": model.diagnostics_["selector"],
            "trial_ids": [m["trial_id"] for m in model.members_],
            "weights": [m["weight"] for m in model.members_],
        }

    if trials != n or len(starts) != 3 or (dispatch is not None and len(dispatch) != n):
        raise RuntimeError("Trial count or portfolio mismatch")
    if not np.array_equal(model.classes_, np.arange(meta["classes"])):
        raise ValueError("Class order differs from the training encoder")
    predictions = np.ascontiguousarray(model.predict_proba(x_test), dtype=float)
    if predictions.shape != (len(x_test), meta["classes"]) or not np.isfinite(predictions).all():
        raise ValueError("Invalid prediction array")
    return {
        "arm": arm,
        "trials": trials,
        "seconds": seconds,
        "search": search,
        "selection": selection,
        "post": seconds - search - selection,
        "members": members,
        "detail": detail,
        "warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught),
        "starts": _digest(starts),
        "dispatch": _digest(dispatch) if dispatch else None,
        "predictions": prediction_digest(predictions),
    }, predictions


def identity(row):
    return tuple(row[k] for k in ("key", "fold", "seed", "arm", "trials"))


def path_for(job):
    return STORAGE / ("-".join(map(str, job)) + ".json")


def measure(job):
    path = path_for(job)
    if path.exists():
        cached = read(path)
        if (
            identity(cached) != job
            or prediction_digest(np.load(path.with_suffix(".npy"), allow_pickle=False))
            != cached["predictions"]
        ):
            raise ValueError(f"Unusable checkpoint for {job}")
        return cached
    key, fold, seed, arm, n = job
    meta, frame, target, splits = PANEL[key]
    train, test = splits[fold]
    row, proba = fit(
        arm,
        n,
        meta,
        frame.iloc[train].reset_index(drop=True),
        LabelEncoder().fit_transform(target[train]),
        frame.iloc[test].reset_index(drop=True),
        seed,
    )
    row.update(
        key=key,
        fold=fold,
        seed=seed,
        name=meta["name"],
        metric=meta["metric"],
        input=meta["input_sha256"],
        split=meta["folds"][fold]["sha256"],
        version=STORAGE.name,
    )
    np.save(path.with_suffix(".npy"), proba, allow_pickle=False)
    _write_json(path, row)
    return row


def allocate(key, arm, fetch):
    budgets = [fetch((key, *case, "stack", 15)).seconds for case in CASES]
    initial = [fetch((key, *case, arm, 15)) for case in CASES]
    counts, extras = match(arm, budgets, initial, lambda i, n: fetch((key, *CASES[i], arm, n)))
    return {"trials": list(counts), "probes": extras}


def worker(job):
    try:
        if len(job) == 3:
            methods = list(ARMS)
            random.Random(_digest(job)).shuffle(methods)
            results = {arm: measure((*job, arm, 15)) for arm in methods}
            if (
                len({r["starts"] for r in results.values()}) != 1
                or results["scaled"]["dispatch"] != results["stack"]["dispatch"]
            ):
                raise ValueError("Paired starts or native search dispatch failed preflight")
        else:
            allocate(*job, lambda k: Clock.from_row(measure(k)))
        gc.collect()
        return job, None
    except Exception:  # noqa: BLE001 - retain traceback while the other workers finish.
        return job, traceback.format_exc()


def reconstruct(rows, manifest, version):
    """Recover every chosen budget using elapsed times only, including unused probes."""
    clocks = {}
    for job, row in rows.items():
        key, fold, seed, arm, n = job
        meta = manifest[key]
        if (
            job != identity(row)
            or row["version"] != version
            or row["input"] != meta["input_sha256"]
            or row["split"] != meta["folds"][fold]["sha256"]
            or row["name"] != meta["name"]
            or row["metric"] != meta["metric"]
            or "score" in row
            or not row["seconds"] > 0
            or row["starts"] != rows[key, fold, seed, "stack", 15]["starts"]
        ):
            raise ValueError(f"Unpaired or invalid observation {job}")
        if arm == "scaled" and n == 15 and row["dispatch"] != rows[key, fold, seed, "stack", 15]["dispatch"]:
            raise ValueError("Stack search dispatches differ")
        clocks[job] = Clock.from_row(row)
    plans = {}
    observed = set()

    def fetch(k):
        observed.add(k)
        return clocks[k]

    for key in sorted(manifest):
        plans[key] = {a: allocate(key, a, fetch) for a in ARMS}
    if observed != rows.keys():
        raise ValueError("Unexpected calibration measurements")
    return plans


def selected(plans):
    for key, methods in plans.items():
        for arm, plan in methods.items():
            for case, n in zip(CASES, plan["trials"], strict=True):
                yield "trials", (key, *case, arm, 15)
                yield "time", (key, *case, arm, n)


def seal():
    rows = {}
    for path in sorted(STORAGE.glob("*.json")):
        row = read(path)
        key = identity(row)
        if (
            path_for(key) != path
            or prediction_digest(np.load(path.with_suffix(".npy"), allow_pickle=False)) != row["predictions"]
        ):
            raise ValueError(f"Checkpoint identity or prediction mismatch at {path}")
        rows[key] = row
    plans = reconstruct(rows, read(LOCK)["manifest"], STORAGE.name)
    raw = "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows.values())
    PROBES.write_bytes(gzip.compress(raw.encode(), mtime=0))
    persist(SCHEDULE, {"lock": STORAGE.name, "clocks": sha(PROBES), "plans": plans})
    print("Sealed", len(rows), "measurements across", len(plans), "datasets", flush=True)


def audit():
    plan = read(SCHEDULE)
    if plan["lock"] != sha(LOCK) or plan["clocks"] != sha(PROBES):
        raise ValueError("The sealed timing record changed")
    with gzip.open(PROBES, "rt") as handle:
        raw = [json.loads(line) for line in handle]
    rows = {identity(r): r for r in raw}
    if len(raw) != len(rows) or plan["plans"] != reconstruct(rows, read(LOCK)["manifest"], plan["lock"]):
        raise ValueError("Timing replay failed")
    return plan["plans"], rows


def score():
    from .analysis import report

    plans, rows = audit()
    evidence = {}
    scores = {}
    for _, job in selected(plans):
        if job in scores:
            continue
        key, fold, *_ = job
        meta, _, labels, splits = PANEL[key]
        train, test = splits[fold]
        y = LabelEncoder().fit(labels[train]).transform(labels[test])
        pred = np.load(path_for(job).with_suffix(".npy"), allow_pickle=False)
        if prediction_digest(pred) != rows[job]["predictions"]:
            raise ValueError("Prediction changed after sealing")
        evidence[path_for(job).stem] = pred
        scores[job] = _score_predictions(pred, y, meta["metric"], np.arange(meta["classes"]))
    persist(
        OUT / "scores.json",
        {"schedule": sha(SCHEDULE), "scores": [[*k, v] for k, v in sorted(scores.items())]},
    )
    np.savez_compressed(STORAGE / "selected.npz", **evidence)
    report()


def main():
    global STORAGE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["train", "score"])
    args = parser.parse_args()
    warnings.simplefilter("ignore", UserWarning)
    PANEL.update(load())
    STORAGE = CACHE / "fits" / sha(LOCK)
    STORAGE.mkdir(exist_ok=True, parents=True)
    if args.phase == "score":
        score()
        return
    if SCHEDULE.exists():
        raise ValueError("Schedule already sealed")
    keys = sorted(
        PANEL,
        key=lambda k: PANEL[k][0]["rows"] * PANEL[k][0]["classes"] ** 0.6 * PANEL[k][0]["features"] ** 0.4,
        reverse=True,
    )
    with threadpool_limits(limits=1), mp.get_context("fork").Pool(4) as pool:
        for phase, jobs in (
            ("fixed", [(key, *case) for key in keys for case in CASES]),
            ("time", [(key, arm) for key in keys for arm in ("fast", "scaled")]),
        ):
            failures = 0
            for i, (job, error) in enumerate(pool.imap_unordered(worker, jobs), 1):
                if error:
                    failures += 1
                    print(job, error, flush=True)
                if i % 5 == 0 or i == len(jobs):
                    print(phase, i, len(jobs), job, failures, flush=True)
            if failures:
                raise ValueError(f"{failures} failed {phase} jobs")
    seal()


if __name__ == "__main__":
    main()
