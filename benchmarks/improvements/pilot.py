"""Fresh end-to-end fits for the fixed-trial development pilot."""

import argparse
import csv
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import platform
import warnings
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import flaml
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import LabelEncoder

from flaml_ensemble import CaruanaAutoML, CostPolicy, EnsembleOptions, estimate_selection_bias

from ..portfolio_run import _score_predictions
from ..run import THREAD_ENV, _digest, _stack_metadata
from ..specialists.collect import AuditSearch, load_panel, settings
from .parity import OUT

SMALL = ("b17", "m07", "r12")
LARGE = ("lb3", "lm1", "lr2")
SEEDS = (42, 137, 2026)
JOBS = [(k, s, "holdout") for k in SMALL + LARGE for s in SEEDS] + [(k, 42, "cv") for k in SMALL]
PANEL = {}
CHECKPOINTS = Path(".cache/improvements/fits")
RUN = {}


def fingerprint(workers):
    """Prevent resuming a block from another version of this experiment."""
    files = sorted(Path("flaml_ensemble").glob("*.py")) + [
        Path(name)
        for name in (
            "benchmarks/improvements/pilot.py",
            "benchmarks/improvements/PROTOCOL.md",
            "benchmarks/specialists/collect.py",
            "benchmarks/specialists/external.py",
            "benchmarks/portfolio_run.py",
            "benchmarks/run.py",
            "results/independent/frozen.json",
            "results/specialists/large.json",
        )
    ]
    versions = {k: version(k) for k in ("flaml", "numpy", "pandas", "scikit-learn", "scipy", "lightgbm")}
    return {
        "source": _digest({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}),
        "versions": versions,
        "python": platform.python_version(),
        "workers": workers,
        "hash_seed": os.getenv("PYTHONHASHSEED"),
    }


def prediction_digest(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def variants(metric, y):
    fast = EnsembleOptions(accelerated=True)
    directed = replace(fast, search_objective="ensemble")
    correct = metric in ("log_loss", "rmse")
    policy = CostPolicy(
        score_tolerance={"roc_auc": 0.001, "log_loss": 0.01, "rmse": 0.01 * float(np.std(y))}[metric]
    )
    return {
        "stack": None,
        "reference": EnsembleOptions(),
        "fast": replace(fast, early_exit=metric != "rmse"),
        "ensemble": directed,
        "diversity": replace(directed, search_objective="diversity"),
        **({"corrective": replace(fast, corrective=True)} if correct else {}),
        "bootstrap": replace(fast, bootstrap_repeats=20),
        "cost": replace(fast, cost_policy=policy),
        "conditional": replace(fast, conditional=True),
        "combined": replace(directed, corrective=correct, bootstrap_repeats=20, cost_policy=policy),
    }


def warm(fn, frame):
    fn(frame)
    samples = []
    for _ in range(5):
        start = perf_counter()
        fn(frame)
        samples.append(1000 * (perf_counter() - start))
    return median(samples)


def timed_predictions(model, frame, name, classification):
    """Measure hard decisions including preprocessing. Probabilities always use the full vote."""
    rows = {}
    if classification and name == "fast":

        def full(x):
            proba = model.predict_proba(x)
            return model.classes_[proba.argmax(axis=1)]

        labels, complete = model.predict(frame), full(frame)
        np.testing.assert_array_equal(labels, complete)
        rows["label_digest"] = prediction_digest(labels)
        rows["full_digest"] = prediction_digest(complete)
        rows["n_labels"] = len(labels)
        rows.update(model.last_early_exit_)
        for size in (1, 100):
            batch = frame.iloc[:size]
            rows[f"full_ms_{size}"] = warm(full, batch)
            rows[f"early_ms_{size}"] = warm(model.predict, batch)
    return rows


def train(name, options, meta, x, y, x_test, y_test, seed, method):
    metric = meta["metric"]
    classes = None if metric == "rmse" else np.unique(y)
    evaluation = {"eval_method": method, "n_splits": 3, "metric": metric}
    evidence = {}
    if name == "stack":
        model = AuditSearch()
        model.extra = evaluation | {"ensemble": {"n_jobs": 1}}
        model.run(x, y, meta, seed, 3, 15)
        obj = model.model
        count = model.modelcount
        elapsed = model.elapsed
        search = model.search_seconds
        selection = 0.0
        stack = _stack_metadata(model)
        members = len(stack["learners"])
        evidence["stack"] = stack
        trace = [(t[0], t[1]) for t in model.trace]
        starts = trace[:3]
        evidence["dispatch"] = trace
    else:
        params = settings(meta["kind"], seed, 3, 15)
        params.pop("starting_points")
        model = CaruanaAutoML(portfolio="cost-three", options=options)
        start = perf_counter()
        model.fit(x, y, **(params | evaluation))
        elapsed = perf_counter() - start
        search, selection = model.search_seconds_, model.selection_seconds_
        obj = model.automl_.vote
        count = model.n_trials_
        members = len({id(estimator) for estimator in obj.estimators})
        starts = [(item["learner"], item["dispatched"]) for item in model.start_trials_]
        evidence.update(model.diagnostics_)
        evidence["members"] = model.members_
        evidence["base_path"] = model.trajectory_
    # Test outcomes are accessed only after all choices in this fit are complete.
    fn = model.predict if classes is None else model.predict_proba
    predictions = fn(x_test)
    score = _score_predictions(predictions, y_test, metric, classes)
    evidence["predictions_digest"] = prediction_digest(predictions)
    evidence["exit"] = timed_predictions(model, x_test, name, classes is not None)
    if count != 15 or len(starts) != 3:
        raise ValueError(f"Budget or starts changed for {name}.")
    record = {
        "key": meta["key"],
        "name": meta["name"],
        "metric": metric,
        "method": name,
        "validation": method,
        "seed": seed,
        "score": score,
        "validation_vote": model.vote_score_ if name != "stack" else None,
        "validation_single": model.single_score_ if name != "stack" else None,
        "seconds": elapsed,
        "search_seconds": search,
        "selection_seconds": selection,
        "post_seconds": elapsed - search - selection,
        "trials": count,
        "members": members,
        "bytes": len(pickle.dumps(obj, protocol=5)),
        "ms_1": warm(model.predict, x_test.iloc[:1]),
        "ms_100": warm(model.predict, x_test.iloc[:100]),
        "starts": _digest(starts),
        "split": meta["folds"][0]["sha256"],
        "input": meta["input_sha256"],
    }
    single = None
    if name == "reference":
        single = fn(x_test, strategy="single")
    return record, evidence, predictions, single


def run_case(job):
    key, seed, method = job
    meta, frame, target, splits = PANEL[key]
    train_rows, test_rows = splits[0]
    x = frame.iloc[train_rows].reset_index(drop=True)
    x_test = frame.iloc[test_rows].reset_index(drop=True)
    y, y_test = target[train_rows], target[test_rows]
    if meta["kind"] != "regression":
        encoder = LabelEncoder().fit(y)
        y, y_test = encoder.transform(y), encoder.transform(y_test)
    entries = list(variants(meta["metric"], y).items())
    if JOBS.index(job) % 2:
        entries.reverse()
    observations, detail, controls = [], {}, {}
    for name, options in entries:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            row, extra, pred, single = train(
                name, options, meta, x.copy(deep=True), y.copy(), x_test, y_test, seed, method
            )
        extra["convergence_warnings"] = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        observations.append(row)
        detail[name] = extra
        if name in ("reference", "fast", "stack"):
            controls[name] = pred
        if single is not None:
            controls["single"] = single
    if len({r["starts"] for r in observations}) != 1:
        raise ValueError("Methods did not receive the same starts.")
    np.testing.assert_array_equal(controls["reference"], controls["fast"])
    for field in ("members", "base_path"):
        if detail["reference"][field] != detail["fast"][field]:
            raise ValueError(f"Accelerator changed {field}")
    for arm in ("ensemble", "diversity", "combined"):
        trace = detail[arm]["guidance"]
        if len(trace) != 15 or detail[arm]["search"]["actual_directed_trials"] != 6:
            raise ValueError(f"Unexpected directed search budget in {job}")
        dispatch = [(r["learner"], r["dispatched"]) for r in trace]
        if dispatch[:9] != detail["stack"]["dispatch"][:9]:
            raise ValueError(f"Guidance changed the individual phase in {job}")
        old = {_digest(t) for t in detail["stack"]["dispatch"]}
        detail[arm]["new_vs_stack"] = len({_digest(t) for t in dispatch[9:]} - old)
    # This is a retrospective, conditional diagnostic. It does not choose a deployed procedure.
    diagnostic = estimate_selection_bias(
        y_test,
        single=controls["single"],
        vote=controls["reference"],
        stack=controls["stack"],
        metric=meta["metric"],
        classes=None if meta["kind"] == "regression" else np.unique(y),
        repeats=20,
        seed=seed,
    )
    return {"run": RUN, "job": job, "runs": observations, "details": detail, "bias": diagnostic}


def checkpoint(job):
    return CHECKPOINTS / _digest(RUN) / ("-".join(map(str, job)) + ".json")


def worker(job):
    path = checkpoint(job)
    if not path.exists():
        output = run_case(job)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(output, allow_nan=False))
        temporary.replace(path)
    return job


def archive():
    blocks = [json.loads(checkpoint(job).read_text()) for job in JOBS]
    rows = [row for block in blocks for row in block["runs"]]
    if any(b["run"] != RUN for b in blocks):
        raise ValueError("Stale run in the checkpoint set.")
    if len(rows) != 203 or [tuple(b["job"]) for b in blocks] != JOBS:
        raise ValueError("Incomplete pilot")
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "pilot.csv").open("w", newline="") as src:
        writer = csv.DictWriter(src, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    text = "".join(json.dumps(b, allow_nan=False, sort_keys=True) + "\n" for b in blocks)
    (OUT / "pilot.jsonl.gz").write_bytes(gzip.compress(text.encode(), mtime=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if flaml.__version__ != "3.1.0" or any(os.getenv(k) != "1" for k in THREAD_ENV):
        raise RuntimeError("Use the pinned environment and single-thread numerical libraries.")
    warnings.simplefilter("ignore", UserWarning)
    for phase, keys in (("dev", SMALL), ("large", LARGE)):
        data = load_panel(phase)
        PANEL.update({k: data[k] for k in keys})
    RUN.update(fingerprint(args.workers))
    (CHECKPOINTS / _digest(RUN)).mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    jobs = sorted(JOBS, key=lambda job: -PANEL[job[0]][0]["rows"])
    with mp.get_context("fork").Pool(args.workers) as pool:
        for i, job in enumerate(pool.imap_unordered(worker, jobs), 1):
            print(i, len(jobs), job, round(perf_counter() - start, 1), flush=True)
    archive()


if __name__ == "__main__":
    main()
