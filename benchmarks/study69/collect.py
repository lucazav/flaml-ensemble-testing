"""Run full FLAML fits, with atomic checkpoints for scheduling and auditing."""

import argparse
import gc
import hashlib
import json
import multiprocessing as mp
import os
import platform
import random
import traceback
import warnings
from importlib.metadata import version
from itertools import product
from pathlib import Path
from time import perf_counter

import flaml
import numpy as np
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits

from ..run import THREAD_ENV, _digest
from ..specialists.collect import load_panel

HERE = Path("benchmarks/study69")
OUT = Path("results/study69")
ROOT = Path(".cache/study69")
SEEDS = (42, 137, 2026)
CASES = tuple(product((0, 5), SEEDS))
ARMS = (
    "stack",
    "scaled",
    "reference",
    "fast",
    "ensemble",
    "diversity",
    "corrective",
    "bootstrap",
    "cost",
    "conditional",
    "combined",
)
PANEL = {}
STORAGE = None


def arms(metric):
    return [
        a
        for a in ARMS
        if not ((a == "scaled" and metric == "rmse") or (a == "corrective" and metric == "roc_auc"))
    ]


def manifest():
    files = ("results/independent/frozen.json", "results/specialists/large.json")
    return {k: v for path in files for k, v in json.loads(Path(path).read_text())["manifest"].items()}


def signature():
    files = [
        *sorted(Path("flaml_ensemble").glob("*.py")),
        HERE / "fit.py",
        HERE / "collect.py",
        HERE / "PROTOCOL.md",
        Path("benchmarks/specialists/collect.py"),
        Path("benchmarks/improvements/pilot.py"),
        Path("benchmarks/run.py"),
        Path("benchmarks/portfolio_run.py"),
        Path("results/independent/frozen.json"),
        Path("results/specialists/large.json"),
    ]
    return {
        "hashes": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "python": platform.python_version(),
        "packages": {
            name: version(name) for name in ("flaml", "numpy", "pandas", "scikit-learn", "scipy", "lightgbm")
        },
        "threads": {key: os.getenv(key) for key in THREAD_ENV},
        "hash_seed": os.getenv("PYTHONHASHSEED"),
    }


def configure():
    global STORAGE
    if (
        flaml.__version__ != "3.1.0"
        or any(os.getenv(k) != "1" for k in THREAD_ENV)
        or os.getenv("PYTHONHASHSEED") != "0"
    ):
        raise RuntimeError(
            "Use the pinned environment, PYTHONHASHSEED=0 and single-thread numerical libraries"
        )
    identity = signature()
    STORAGE = ROOT / _digest(identity)
    STORAGE.mkdir(exist_ok=True, parents=True)
    (STORAGE / "version.json").write_text(json.dumps(identity, indent=2) + "\n")
    return STORAGE


def path_for(key, fold, seed, arm, n):
    return STORAGE / key / f"{fold}-{seed}-{arm}-{n}.json"


def data_for(key, fold):
    meta, frame, target, splits = PANEL[key]
    train, test = splits[fold]
    x = frame.iloc[train].reset_index(drop=True)
    xt = frame.iloc[test].reset_index(drop=True)
    y, yt = target[train], target[test]
    if meta["kind"] != "regression":
        encoder = LabelEncoder().fit(y)
        y, yt = encoder.transform(y), encoder.transform(yt)
    return meta, x, y, xt, yt


def measure(job, data):
    from .fit import fit

    key, fold, seed, arm, n = job
    meta, x, y, xt, yt = data
    path = path_for(*job)
    if path.exists():
        return json.loads(path.read_text())
    path.parent.mkdir(parents=True, exist_ok=True)
    if not (3 <= n <= 96 and arm in arms(meta["metric"]) and (fold, seed) in CASES):
        raise ValueError(f"Outside protocol {job}")
    row = fit(arm, n, meta, x.copy(deep=True), y.copy(), xt.copy(deep=True), yt.copy(), seed)
    if row["trials"] != n or row["arm"] != arm or not row["seconds"] > 0 or not np.isfinite(row["score"]):
        raise ValueError(f"Invalid fit {job}")
    row.update(
        key=key,
        name=meta["name"],
        fold=fold,
        seed=seed,
        metric=meta["metric"],
        input=meta["input_sha256"],
        split=meta["folds"][fold]["sha256"],
        version=STORAGE.name,
    )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, allow_nan=False, sort_keys=True))
    tmp.replace(path)
    return row


def fixed(job):
    key, fold, _seed = job
    data = data_for(key, fold)
    methods = arms(data[0]["metric"])
    random.Random(_digest(job)).shuffle(methods)
    for arm in methods:
        measure((*job, arm, 15), data)
    gc.collect()
    return len(methods)


def worker(item):
    phase, job = item
    try:
        if phase == "fixed":
            return job, fixed(job)
        from .schedule import allocate

        return job, allocate(*job)
    except Exception:  # noqa: BLE001 - record the complete failing case and continue the other jobs.
        return job, traceback.format_exc()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["fixed", "time"])
    parser.add_argument("--keys", nargs="*")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    warnings.simplefilter("ignore", UserWarning)
    print("Cache", configure(), flush=True)
    for phase in ("dev", "large"):
        PANEL.update(load_panel(phase))
    sizes = {
        k: m["rows"] * max(4, m["features"])
        for k, (m, *_) in PANEL.items()
        if not args.keys or k in args.keys
    }
    if len(sizes) != (len(args.keys) if args.keys else 69):
        raise ValueError("Panel mismatch")
    if args.phase == "fixed":
        jobs = [(k, f, s) for k in sizes for f, s in CASES]
        jobs = [
            j
            for j in jobs
            if any(not path_for(*j, arm, 15).exists() for arm in arms(PANEL[j[0]][0]["metric"]))
        ]
    else:
        jobs = [(k, a) for k in sizes for a in arms(PANEL[k][0]["metric"]) if a != "stack"]
    jobs.sort(key=lambda j: -sizes[j[0]])
    start = perf_counter()
    fails = 0
    with threadpool_limits(limits=1), mp.get_context("fork").Pool(args.workers) as pool:
        for i, (job, status) in enumerate(pool.imap_unordered(worker, [(args.phase, j) for j in jobs]), 1):
            fails += isinstance(status, str)
            print(i, len(jobs), round(perf_counter() - start, 1), job, status, flush=True)
            if fails >= 10 and fails > i // 2:
                raise RuntimeError("Repeated failures, see log")
    if fails:
        raise RuntimeError(f"Incomplete tasks: {fails}")


if __name__ == "__main__":
    main()
