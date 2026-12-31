"""Measure the common FLAML search prefixes and native stack on the two locked panels."""

import argparse
import gc
import hashlib
import json
import multiprocessing as mp
import pickle
import traceback
import warnings
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits

from ..confirm.panel import load
from ..run import _digest, _stack_metadata, _write_json
from ..specialists.collect import AuditSearch, Library, load_panel, settings
from ..study69.collect import signature
from . import CACHE, CASES, OUT

PANEL = {}


def fingerprint(files):
    return {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sorted(files)}


def lock(path, data):
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(data)):
            raise ValueError(f"Different experiment at {path}, use a clean results directory")
    else:
        _write_json(path, data)


def load_all():
    earlier = load_panel("dev") | load_panel("large")
    later = load()
    if len(earlier) != 69 or len(later) != 36 or earlier.keys() & later.keys():
        raise ValueError("Panel identity error")
    return earlier | later


class LongLibrary(Library):
    def run(self, X, y, info, seed, size, limit):
        super().run(X, y, info, seed, size, 144)


def train_stack(meta, x, y, xt, seed, n):
    args = settings(meta["kind"], seed, 3, n)
    args.update(eval_method="holdout", n_splits=3, metric=meta["metric"], ensemble={"n_jobs": 1})
    model = AuditSearch()
    model.initial = deepcopy(args["starting_points"])
    model.prefix = 3
    model.trace = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.clock = perf_counter()
        model.fit(x, y, **args)
        elapsed = perf_counter() - model.clock
    if n != model.modelcount or len(model.trace) != n:
        raise ValueError("Native stack stopped early")
    predict = model.predict if meta["kind"] == "regression" else model.predict_proba
    return {
        "trace": model.trace,
        "seconds": elapsed,
        "search": model.search_seconds,
        "warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught),
        "detail": _stack_metadata(model),
        "pred": np.asarray(predict(xt), dtype=float),
    }


def training(data, fold):
    meta, x, labels, splits = data
    tr, te = splits[fold]
    y = labels[tr]
    if meta["kind"] != "regression":
        y = LabelEncoder().fit_transform(y)
    return meta, x.iloc[tr].reset_index(drop=True), y, x.iloc[te].reset_index(drop=True)


def path(job, phase="library"):
    return CACHE / phase / ("-".join(map(str, job)) + ".pkl")


def read(job, phase="library"):
    with path(job, phase).open("rb") as f:
        return pickle.load(f)  # Only read the locally generated measurement cache.


def store(job, result, phase="library"):
    dest = path(job, phase)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(result, f, protocol=5)
    tmp.replace(dest)


def same_dispatch(library, native):
    return library["trace"][: len(native["trace"])] == native["trace"]


def measure(job):
    key, fold, seed = job
    meta, x, y, xt = training(PANEL[key], fold)
    stack = train_stack(meta, x.copy(), y.copy(), xt, seed, 15)
    lib = LongLibrary().record(x, y, xt, meta, seed, 3, 1, 1.40 * stack["seconds"])
    if not same_dispatch(lib, stack):
        raise ValueError(f"Different search paths in {job}")
    keep = ("validation", "y", "losses", "times", "ids", "refit", "test_pred", "trace")
    return {
        "job": job,
        "library": {k: lib[k] for k in keep},
        "stack": stack,
        "metric": meta["metric"],
        "name": meta["name"],
        "input": meta["input_sha256"],
        "split": meta["folds"][fold]["sha256"],
    }


def work(job):
    if path(job).exists():
        return job, "cached", 0
    try:
        row = measure(job)
        store(job, row)
        return job, "ok", len(row["library"]["trace"])
    except Exception:
        return job, traceback.format_exc(), 0
    finally:
        gc.collect()


def pool_map(func, jobs, workers=4):
    failed = []
    start = perf_counter()
    with threadpool_limits(limits=1), mp.get_context("fork").Pool(workers) as pool:
        for i, (job, status, count) in enumerate(pool.imap_unordered(func, jobs), 1):
            if status not in ("cached", "ok"):
                print(job, status, flush=True)
                failed.append(job)
            if i % 12 == 0 or i == len(jobs) or i == 1:
                print(
                    i,
                    "of",
                    len(jobs),
                    round(perf_counter() - start, 1),
                    job,
                    status[:6],
                    count,
                    len(failed),
                    "failed",
                    flush=True,
                )
    if failed:
        raise RuntimeError(f"Failed jobs: {failed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keys", nargs="+")
    args = parser.parse_args()
    warnings.simplefilter("ignore", UserWarning)
    PANEL.update(load_all())
    identity = signature()
    files = [
        Path(__file__),
        Path("benchmarks/study105/__init__.py"),
        Path("benchmarks/study105/PROTOCOL.md"),
        Path("results/confirm/frozen.json"),
        Path("benchmarks/confirm/panel.py"),
    ]
    identity["study"] = fingerprint([p.relative_to(Path.cwd()) if p.is_absolute() else p for p in files])
    identity["cases"] = CASES
    identity["base"] = "701bae77fb6d66d50239ba8789590a5334e6462d"
    identity["inputs"] = {
        k: [m["input_sha256"], *[m["folds"][i]["sha256"] for i in (0, 5)]] for k, (m, *_) in PANEL.items()
    }
    lock(OUT / "inputs.json", identity)
    lock(CACHE / "identity.json", {"id": _digest(identity)})
    keys = args.keys or sorted(PANEL, key=lambda k: -PANEL[k][1].size)
    jobs = [(k, *case) for k in keys for case in CASES]
    pool_map(work, jobs)


if __name__ == "__main__":
    main()
