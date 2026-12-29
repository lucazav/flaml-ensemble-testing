"""Run independent matched-time experiments on the prespecified external panel."""

import argparse
import hashlib
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import timed
from .run import THREAD_ENV, _digest, _write_json

PANEL_FILE = Path(__file__).with_name("validation_panel.json")
PANEL = json.loads(PANEL_FILE.read_text(encoding="utf-8"))
SOURCES = {entry["source"]["task_id"]: entry["source"] for entry in PANEL["tasks"]}
TASKS = {key: (s["name"], s["metric"]) for key, s in SOURCES.items()}
LEVELS = tuple(PANEL["multipliers"])
OUTPUT = Path("results/validation")


def check_panel(previous):
    if previous["split"] != PANEL["split"]:
        raise ValueError("The OpenML split settings must match the data loader")
    if len(SOURCES) != len(PANEL["tasks"]):
        raise ValueError("Duplicate OpenML task ID")
    for field in ("task_id", "dataset_id", "name", "data_sha256"):
        old = {str(s[field]).casefold() for s in previous["tasks"]}
        new = {str(s[field]).casefold() for s in SOURCES.values()}
        if old & new or len(new) != len(SOURCES):
            raise ValueError(f"Overlap or duplicate in {field}")


def budgets(level):
    if level not in LEVELS:
        raise ValueError("Unknown budget level")
    result = {}
    for entry in PANEL["tasks"]:
        pilot = entry["pilot_seconds"].copy()
        # The controller divides the pilot search and selection times by 30.
        # Convert only the quantities used for per-trial initialization.
        for key in ("single", "selection"):
            pilot[key] *= 30 / PANEL["trials_pilot"]
        # Keep the pilot stack-minus-single overhead unchanged.
        pilot["stack"] += pilot["single"] - entry["pilot_seconds"]["single"]
        result[entry["source"]["task_id"]] = {
            "name": entry["source"]["name"],
            "seconds_per_fit": round(level * entry["base_seconds"], 6),
            "pilot_seconds": pilot,
        }
    return result


def configuration(workers, level):
    config = timed._config(workers)
    config.update(
        level=level,
        budgets={str(t): b for t, b in budgets(level).items()},
        min_trials=PANEL["min_trials"],
        max_trials=PANEL["max_trials"],
    )
    for path in (PANEL_FILE, Path(__file__)):
        config["source_sha256"][f"benchmarks/{path.name}"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return config


def _initialize_worker():
    from . import data

    # These settings are local to spawned processes dedicated to this study.
    check_panel(data._MANIFEST)
    data._SOURCES.update(SOURCES)
    data.TASKS.update(TASKS)
    timed.MIN_TRIALS = PANEL["min_trials"]
    timed.MAX_TRIALS = PANEL["max_trials"]
    timed._warmup()


def _job(task, method, level, cache, runs, identity):
    # A worker handles one complete block at a time. Budgets never share history.
    timed.BUDGETS = budgets(level)
    return timed._block(task, method, len(timed.CASES), cache, runs, identity)


def main(argv=None):
    for name in THREAD_ENV:
        os.environ[name] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    parser.add_argument("--cache", type=Path, default=Path(".cache/openml"))
    parser.add_argument("--runs", type=Path, default=Path(".cache/validation"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--levels", type=int, choices=LEVELS, nargs="+", default=LEVELS)
    args = parser.parse_args(argv)
    configs = {k: configuration(args.workers, k) for k in args.levels}
    ids = {k: _digest(config) for k, config in configs.items()}
    blocks = {k: {} for k in configs}
    jobs = []
    for i, t in enumerate(TASKS):
        for j, k in enumerate(configs):
            offset = (i + j) % len(timed.METHODS)
            for m in timed.METHODS[offset:] + timed.METHODS[:offset]:
                jobs.append((t, m, k))
    jobs.sort(key=lambda job: -configs[job[2]]["budgets"][str(job[0])]["seconds_per_fit"])
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_initialize_worker,
    ) as pool:
        futures = {pool.submit(_job, t, m, k, args.cache, args.runs, ids[k]): (t, m, k) for t, m, k in jobs}
        errors = []
        for i, future in enumerate(as_completed(futures), 1):
            t, m, k = futures[future]
            error = future.exception()
            if error is not None:
                print(f"FAILED {t} {m} {k}x: {error!r}", flush=True)
                errors.append((t, m, k))
                continue
            blocks[k][t, m] = future.result()
            print(f"Finished {i}/{len(jobs)} blocks: {t} {m} {k}x", flush=True)
            if len(blocks[k]) == len(TASKS) * len(timed.METHODS):
                out = args.output / f"{k}x" / "runs.json"
                _write_json(
                    out,
                    {
                        "configuration": configs[k],
                        "configuration_id": ids[k],
                        "blocks": [blocks[k][t, m] for t in TASKS for m in timed.METHODS],
                    },
                )
                print(f"Wrote {out}", flush=True)
    if errors:
        raise RuntimeError(f"Incomplete budget blocks: {errors}")


if __name__ == "__main__":
    main()
