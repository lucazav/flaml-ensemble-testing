"""Freeze and execute the independent panel. Run as a module on Linux."""

import argparse
import fcntl
import gzip
import hashlib
import json
import multiprocessing
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

from threadpoolctl import threadpool_limits

from . import independent_data as data
from . import independent_fit as fit
from . import timed
from .ablation_run import write_archive
from .run import THREAD_ENV, _configuration, _digest, _read_json, _write_json

ROOT = Path(__file__).resolve().parents[1]
BASE = "23242168068d22f2052e3e111ab8df7fbf9c8ab0"
PROTOCOL = "bef4f7ef8bd687a27570c18eefbc153e34eef14c"
_STATE = {}


def log(*args):
    print(datetime.now(timezone.utc).isoformat(timespec="seconds"), *args, flush=True)


def configuration(panel, workers):
    cfg = _configuration(workers, "single")
    frozen = _read_json(ROOT / "results/expanded_portfolio/main/frozen.json", {})["source_sha256"]
    paths = list(frozen) + [
        "benchmarks/advisor.py",
        "benchmarks/portfolio_report.py",
        "benchmarks/INDEPENDENT_PROTOCOL.md",
        "benchmarks/portfolio/sources.json",
        "benchmarks/portfolio/v1.json",
        "benchmarks/portfolio/cost-v1.json",
        "benchmarks/portfolio/cost-six.json",
    ]
    for stem in ("binary", "multiclass", "regression", "data", "fit", "run", "sources", "audit", "report"):
        paths += [
            p.relative_to(ROOT).as_posix()
            for p in (ROOT / "benchmarks").glob("independent_" + stem + ".*")
            if p.suffix in (".py", ".json")
        ]
    checks = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sorted(paths)}
    if any(checks[name] != h for name, h in frozen.items()):
        raise ValueError("Frozen search code has changed")
    return {
        "base": BASE,
        "protocol": PROTOCOL,
        "sources": checks,
        "environment": {key: cfg[key] for key in ("workers", "platform", "versions", "thread_environment")},
        "cases": [list(c) for c in timed.CASES],
        "levels": list(fit.LEVELS),
        "manifest": {key: entry[0] for key, entry in panel.items()},
    }


def install(panel, directory, identity, plans, choices):
    # Workers fork from a single-threaded coordinator and share read-only tables.
    _STATE.update(panel=panel, directory=directory, identity=identity, plans=plans, choices=choices)


def _freeze(path, document):
    if path.exists():
        if _digest(_read_json(path, None)) != _digest(document):
            raise ValueError(f"Freeze mismatch for {path}")
    else:
        _write_json(path, document)


def _prepare(job):
    key, fold = job
    info, X, y, folds = _STATE["panel"][key]
    path = _STATE["directory"] / "train" / f"{key}-{fold}.json"
    tag = [_STATE["identity"], key, fold]
    if path.exists():
        cached = _read_json(path, None)
        if cached["tag"] != tag or cached["digest"] != _digest(cached["payload"]):
            raise ValueError(f"Invalid training checkpoint {path}")
        return cached["payload"]
    if fold == -1:
        row = fit.calibrate(info, X, y, folds)
    else:
        train, _ = folds[fold]
        row = fit.select(X.iloc[train].reset_index(drop=True), y[train], info["kind"])
    _write_json(path, {"tag": tag, "digest": _digest(row), "payload": row})
    return row


def schedule(plans):
    """Prioritize the primary time level, rotating method order across tasks."""
    for level in fit.LEVELS:
        methods = fit.arms(level)
        for i, key in enumerate(sorted(plans, key=lambda k: -plans[k]["base"])):
            start = (i + int(level[1:])) % len(methods)
            for arm in methods[start:] + methods[:start]:
                yield key, level, arm


def _checkpoint(job):
    key, level, arm = job
    path = _STATE["directory"] / level / f"{key}-{arm}.json"
    tag = [_STATE["identity"], *job]
    saved = _read_json(path, None)
    if saved is None:
        return path, tag, []
    rows = saved["rows"]
    if (
        saved["tag"] != tag
        or _digest(rows) != saved["digest"]
        or len(rows) > len(timed.CASES)
        or [(r["fold"], r["seed"]) for r in rows] != timed.CASES[: len(rows)]
    ):
        raise ValueError(f"Invalid checkpoint {path}")
    return path, tag, rows


def block(job, *, count=30):
    key, level, arm = job
    info, X, y, folds = _STATE["panel"][key]
    path, tag, rows = _checkpoint(job)
    for fold, seed in timed.CASES[len(rows) : count]:
        choice = _STATE["choices"][(key, fold)] if arm in "IJ" else None
        row = fit.case(info, X, y, folds[fold], arm, level, seed, _STATE["plans"][key], choice, rows)
        row.update(key=key, fold=fold, split=info["folds"][fold]["sha256"])
        rows.append(row)
        _write_json(path, {"tag": tag, "digest": _digest(rows), "rows": rows})
    return Counter(r["status"] for r in rows)


def _write_level(output, level, jobs):
    path = output / f"{level}.jsonl.gz"
    with NamedTemporaryFile(dir=output, delete=False) as handle:
        temp = Path(handle.name)
        with gzip.GzipFile(filename="", mode="wb", fileobj=handle, mtime=0) as archive:
            for job in jobs:
                _, _, rows = _checkpoint(job)
                if len(rows) != len(timed.CASES):
                    raise ValueError(f"Incomplete block {job}")
                for row in rows:
                    archive.write(
                        (
                            json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
                        ).encode()
                    )
    temp.replace(path)
    _freeze(
        output / f"{level}.sha256.json",
        {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "identity": _STATE["identity"]},
    )


def _start():
    threadpool_limits(limits=1)
    timed._warmup()


def _pool(workers):
    return ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork"), initializer=_start
    )


def prepare(workers, panel, output):
    order = sorted(panel, key=lambda k: -panel[k][0]["rows"] * panel[k][0]["features"])
    plans, choices = {}, {}
    with _pool(workers) as pool:
        for phase in ("calibration", "selection"):
            jobs = [(key, f) for key in order for f in ([-1] if phase == "calibration" else range(10))]
            futures = {pool.submit(_prepare, job): job for job in jobs}
            for i, future in enumerate(as_completed(futures), 1):
                job = futures[future]
                result = future.result()
                if phase == "calibration":
                    plans[job[0]] = result
                else:
                    choices[job] = result
                    if result["status"] != "ok":
                        log("selection failure", job, result["error"])
                if i % 20 == 0 or i == len(jobs):
                    log(phase, i, len(jobs))
            if phase == "calibration":
                _freeze(output / "calibration.json", plans)
                log("sum of base allowances", round(sum(p["base"] for p in plans.values()), 3))
    serialized = {key: [choices[key, f] for f in range(10)] for key in sorted(panel)}
    write_archive(output / "choices.json.gz", serialized)
    return dict(sorted(plans.items())), choices, _digest(serialized)


def run(args, panel):
    cfg = configuration(panel, args.workers)
    output = args.output
    _freeze(output / "frozen.json", cfg)
    stamp = _digest(cfg)
    install(panel, args.checkpoints, stamp, {}, {})
    log("input freeze", stamp, len(panel))
    if args.phase == "freeze":
        return
    if args.phase == "run":
        plans = dict(sorted(_read_json(output / "calibration.json", {}).items()))
        with gzip.open(output / "choices.json.gz", "rt") as source:
            saved = json.load(source)
        choices = {(k, i): v for k, folds in saved.items() for i, v in enumerate(folds)}
        digest = _digest(saved)
    else:
        plans, choices, digest = prepare(args.workers, panel, output)
    lock = {"configuration": stamp, "calibration": _digest(plans), "choices": digest}
    if args.phase == "run" and not (output / "lock.json").exists():
        raise ValueError("Missing training lock")
    _freeze(output / "lock.json", lock)
    if args.phase == "prepare":
        return
    install(panel, args.checkpoints, _digest(lock), plans, choices)
    with _pool(args.workers) as pool:
        for level in args.levels:
            jobs = [job for job in schedule(plans) if job[1] == level]
            pending = {pool.submit(block, job): job for job in jobs}
            counts = Counter()
            for i, future in enumerate(as_completed(pending), 1):
                status = future.result()
                counts.update(status)
                if status["failed"]:
                    log("failure", pending[future], status)
                if i % 10 == 0 or i == len(jobs):
                    log(level, i, len(jobs), dict(counts))
            _write_level(output, level, jobs)
            log("archived", level)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["freeze", "prepare", "run", "all"], default="all")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--output", type=Path, default=data.OUTPUT)
    parser.add_argument("--checkpoints", type=Path, default=data.CACHE / "cases")
    parser.add_argument("--cache", type=Path, default=data.CACHE)
    parser.add_argument("--levels", nargs="+", choices=fit.LEVELS, default=fit.LEVELS)
    args = parser.parse_args()
    for name in THREAD_ENV:
        os.environ[name] = "1"
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    with (args.checkpoints / ".lock").open("a") as guard, threadpool_limits(1):
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        panel = data.panel(args.cache)
        from .independent_sources import screen

        evidence = _read_json(args.output / "screen.json", None)
        if (
            evidence is None
            or len(evidence["prior"]) != 44
            or screen(panel, evidence["prior"]) != evidence["current"]
        ):
            raise ValueError("First run python -m benchmarks.independent_sources to check the panel")
        run(args, panel)


if __name__ == "__main__":
    main()
