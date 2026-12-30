"""Run paired fixed-trial searches and six selector replays per search."""

import argparse
import gzip
import hashlib
import json
import multiprocessing
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import portfolio_run as shared
from . import timed, validation
from .run import THREAD_ENV, _digest, _error, _write_json

ROOT = Path(__file__).resolve().parents[1]
MAIN = Path("results/ablation")
CACHE = Path(".cache/ablation")
KEY = ("task_id", "fold", "seed", "trials", "prefix")


def configuration(workers, smoke=False):
    """Fingerprint the measurement code and design separately from analysis code."""
    from flaml_portfolio import load_portfolio

    from .ablation_fit import SELECTORS

    portfolio = load_portfolio(ROOT / shared.PORTFOLIO_FILE)
    provenance = shared._verify_main_artifact(portfolio)
    base = shared._configuration(workers, "main", portfolio, provenance=provenance)
    sources = base["source_sha256"]
    for name in (
        "benchmarks/ablation_run.py",
        "benchmarks/ablation_fit.py",
        "benchmarks/ABLATION_PROTOCOL.md",
        "benchmarks/portfolio_run.py",
        "benchmarks/portfolio_data.py",
    ):
        sources[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    panels = ("synthetic",) if smoke else ("original", "later")
    tasks = [
        {"panel": panel, "task_id": task_id, "name": name, "metric": metric}
        for panel in panels
        for task_id, (name, metric) in shared._tasks(panel).items()
    ]
    return {
        "schema_version": 1,
        "matrix": "smoke" if smoke else "main",
        "environment": base["environment"],
        "source_sha256": sources,
        "portfolio_digest": portfolio.sha256,
        "offline_provenance": provenance,
        "tasks": tasks,
        "cases": [list(case) for case in (timed.CASES[:1] if smoke else timed.CASES)],
        "selectors": list(SELECTORS),
        "prefixes": [0, 3, 15],
        "trial_counts": [15, 30],
    }


def case_key(row):
    return tuple(row[field] for field in KEY)


def expected_cases(config):
    digest = _digest(config)
    return sorted(
        (
            dict(task, fold=fold, seed=seed, trials=trials, prefix=prefix, configuration_id=digest)
            for task in config["tasks"]
            for fold, seed in config["cases"]
            for trials in config["trial_counts"]
            for prefix in config["prefixes"]
        ),
        key=case_key,
    )


def validate_identity(row, expected):
    if any(row.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Wrong case identity or split for {case_key(expected)}")
    if row.get("record_sha256") != shared.record_digest(row):
        raise ValueError(f"Invalid record digest for {case_key(expected)}")
    if row.get("status") not in ("ok", "failed") or ("error" in row) != (row["status"] == "failed"):
        raise ValueError(f"Invalid case status for {case_key(expected)}")


def execute(identity, X, y, train, test, fingerprint, portfolio, path, *, fit):
    """Resume one exact identity or persist the complete outcome, including errors."""
    row = identity | {
        "data_fingerprint": fingerprint,
        "split_fingerprint": shared._split_fingerprint(fingerprint, identity["fold"], train, test),
        "train_rows": len(train),
        "test_rows": len(test),
    }
    prior = shared._read_record(path)
    if prior is not None:
        validate_identity(prior, row)
        return prior
    try:
        result = fit(
            X,
            y,
            train,
            test,
            portfolio=portfolio,
            **{k: identity[k] for k in ("metric", "seed", "trials", "prefix")},
        )
    except Exception as exc:  # noqa: BLE001 - record every failed fit in the planned denominator.
        row.update(status="failed", error=_error(exc))
        print(f"Failure {case_key(row)} {row['error']}", flush=True)
    else:
        if result.keys() & row.keys():
            raise ValueError("Fit attempted to replace case metadata")
        row.update(result, status="ok")
    row["record_sha256"] = shared.record_digest(row)
    _write_json(path, row)
    return row


def _jobs(cases):
    # Schedule large folds first. The historical pilot times contain no test scores.
    hints = {**timed.BUDGETS, **validation.budgets(2)}
    blocks = defaultdict(list)
    for case in cases:
        blocks[case["task_id"], case["fold"]].append(case)
    for key in sorted(blocks, key=lambda k: -hints.get(k[0], {}).get("seconds_per_fit", 0)):
        task, fold = key
        block = blocks[key]
        # Rotate both factors across folds. Every fit starts a fresh search.
        offset = (task + fold) % len(block)
        yield block[offset:] + block[:offset]


def _block(cases, cache, checkpoints, portfolio):
    from threadpoolctl import threadpool_limits

    from .ablation_fit import run_case

    task, fold = cases[0]["task_id"], cases[0]["fold"]
    X, y, splits, fingerprint = shared._load_task(task, cache)
    train, test = splits[fold]
    results = []
    with threadpool_limits(1):
        for identity in cases:
            path = checkpoints / ("-".join(map(str, case_key(identity))) + ".json")
            results.append(execute(identity, X, y, train, test, fingerprint, portfolio, path, fit=run_case))
    return results


def write_archive(path, document):
    """Atomically publish a portable archive with no filename or clock metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            with gzip.GzipFile(filename="", mode="wb", fileobj=handle, mtime=0, compresslevel=6) as target:
                target.write(
                    json.dumps(document, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
                )
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cache", type=Path, default=Path(".cache/openml"))
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    out = args.output or (CACHE / "smoke" if args.smoke else MAIN)
    checkpoints = args.checkpoints or CACHE / ("smoke-checkpoints" if args.smoke else "main-checkpoints")
    if args.smoke and any(p.resolve().is_relative_to((ROOT / MAIN).resolve()) for p in (out, checkpoints)):
        parser.error("Smoke files must be separate from the main study")
    if out.resolve() == checkpoints.resolve():
        parser.error("Use separate output and checkpoint directories")
    for name in THREAD_ENV:
        os.environ[name] = "1"
    from flaml_portfolio import load_portfolio

    config = configuration(args.workers, args.smoke)
    cases = expected_cases(config)
    portfolio = load_portfolio(ROOT / shared.PORTFOLIO_FILE)
    if portfolio.sha256 != config["portfolio_digest"]:
        raise ValueError("Portfolio changed before launch")
    with shared._lock(out / ".runner.lock"), shared._lock(checkpoints / ".runner.lock"):
        shared._freeze(out / "frozen.json", config)
        shared._freeze(checkpoints / "frozen.json", config)
        rows = []
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=timed._warmup,
        ) as pool:
            jobs = [pool.submit(_block, block, args.cache, checkpoints, portfolio) for block in _jobs(cases)]
            for index, job in enumerate(as_completed(jobs), 1):
                batch = job.result()
                rows.extend(batch)
                label = batch[0]
                print(
                    f"{index}/{len(jobs)} folds, {len(rows)}/{len(cases)} searches. "
                    f"Finished {label['name']} fold {label['fold']}",
                    flush=True,
                )
        rows.sort(key=case_key)
        for row, identity in zip(rows, cases, strict=True):
            validate_identity(row, identity)
        write_archive(
            out / "runs.json.gz", {"configuration": config, "configuration_id": _digest(config), "rows": rows}
        )
        failures = sum(row["status"] == "failed" for row in rows)
        print(f"Wrote {len(rows)} searches including {failures} failures", flush=True)
        if failures and args.smoke:
            raise RuntimeError("Investigate failed smoke searches before launch")


if __name__ == "__main__":
    main()
