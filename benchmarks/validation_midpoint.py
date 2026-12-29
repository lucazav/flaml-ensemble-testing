"""Measure an exploratory 1.5× budget without altering the frozen three-level run."""

import argparse
import hashlib
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import timed, validation
from .run import THREAD_ENV, _digest, _write_json

LEVEL = 1.5
OUTPUT = validation.OUTPUT / "1.5x"


def budgets():
    """Use the arithmetic midpoint between the original 1× and 2× allowances."""
    entries = validation.budgets(1)
    for b in entries.values():
        b["seconds_per_fit"] = round(LEVEL * b["seconds_per_fit"], 6)
    return entries


def configuration(workers):
    config = validation.configuration(workers, 1)
    config["level"] = LEVEL
    config["budgets"] = {str(t): b for t, b in budgets().items()}
    path = Path(__file__)
    config["source_sha256"][f"benchmarks/{path.name}"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return config


def _initialize_worker():
    validation._initialize_worker()
    timed.BUDGETS = budgets()


def main(argv=None):
    for name in THREAD_ENV:
        os.environ[name] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    parser.add_argument("--cache", type=Path, default=Path(".cache/openml"))
    parser.add_argument("--runs", type=Path, default=Path(".cache/validation"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    config = configuration(args.workers)
    identity = _digest(config)
    blocks = {}
    jobs = []
    for i, t in enumerate(validation.TASKS):
        offset = i % len(timed.METHODS)
        jobs.extend((t, m) for m in timed.METHODS[offset:] + timed.METHODS[:offset])
    jobs.sort(key=lambda job: -config["budgets"][str(job[0])]["seconds_per_fit"])
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_initialize_worker,
    ) as pool:
        futures = {
            pool.submit(timed._block, t, m, len(timed.CASES), args.cache, args.runs, identity): (t, m)
            for t, m in jobs
        }
        for i, future in enumerate(as_completed(futures), 1):
            blocks[futures[future]] = future.result()
            print(f"Finished {i}/{len(jobs)} blocks: {futures[future]}", flush=True)
    _write_json(
        args.output / "runs.json",
        {
            "configuration": config,
            "configuration_id": identity,
            "blocks": [blocks[t, m] for t in validation.TASKS for m in timed.METHODS],
        },
    )


if __name__ == "__main__":
    main()
