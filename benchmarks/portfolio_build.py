"""Fit the frozen tree grid on development data and learn the three starting queues."""

import argparse
import csv
import hashlib
import io
import json
import multiprocessing
import os
import platform
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from flaml_portfolio._search import PortfolioSearch, matches_start
from flaml_portfolio.portfolio import KINDS, LEARNERS, PORTFOLIO_SIZE, Point, Portfolio

from .portfolio_data import (
    DEFAULT_CACHE,
    FOLDS,
    PORTFOLIO_DIR,
    ROOT,
    SOURCE_MANIFEST,
    grid,
    grid_digest,
    load_manifest,
    load_task,
)
from .run import THREAD_ENV, _digest, _read_json, _write_json

SEED = 701
OFFLINE_DIR = ROOT / "results" / "portfolio" / "offline"
CHECKPOINT_DIR = Path(".cache/portfolio/offline")
ARTIFACT = PORTFOLIO_DIR / "v1.json"
_COLUMNS = (
    "task_id",
    "kind",
    "fold",
    "seed",
    "data_fingerprint",
    "train_rows",
    "fit_seconds",
    "trial_id",
    "learner",
    "queue_position",
    "requested_id",
    "requested",
    "dispatched",
    "effective_id",
    "effective",
    "seconds",
    "valid",
    "loss",
    "failure",
)


def _ranked_order(losses, costs, points, size):
    points = tuple(points)
    losses, costs = np.asarray(losses, dtype=float), np.asarray(costs, dtype=float)
    if (
        losses.ndim != 2
        or not losses.shape[0]
        or losses.shape[1] != len(points)
        or costs.shape != losses.shape
    ):
        raise ValueError("Losses and costs must be matching, nonempty task-by-point matrices")
    if not np.isfinite(losses).all() or not np.isfinite(costs).all() or (costs < 0).any():
        raise ValueError("Losses and costs must be finite and costs must be nonnegative")
    if not isinstance(size, (int, np.integer)) or isinstance(size, bool) or not 1 <= size <= len(points):
        raise ValueError("Portfolio size must be a positive integer no greater than the number of points")

    ids = tuple(point.id for point in points)
    if len(set(ids)) != len(points):
        raise ValueError("Expected distinct grid points")
    trees = [point.config["n_estimators"] for point in points]
    ranks = rankdata(losses, axis=1, method="average")
    median_cost = np.median(costs, axis=0)
    best = np.full(losses.shape[0], np.inf)
    used = set()
    slots = []
    rationale = []
    for index in range(size):
        learner = LEARNERS[index % len(LEARNERS)]
        cheap = index < len(LEARNERS)
        objectives = [
            (float(np.minimum(best, ranks[:, i]).mean()), float(median_cost[i]), ids[i], i)
            for i, point in enumerate(points)
            if i not in used and point.learner == learner and (not cheap or trees[i] <= 12)
        ]
        if not objectives:
            raise ValueError(f"No eligible {learner} point for portfolio position {index + 1}")
        mean_rank, seconds, point_id, chosen = min(objectives)
        best = np.minimum(best, ranks[:, chosen])
        used.add(chosen)
        slots.append(points[chosen])
        rationale.append(
            {
                "position": index + 1,
                "learner": learner,
                "requested_id": point_id,
                "n_estimators": trees[chosen],
                "mean_best_rank": mean_rank,
                "median_fit_seconds": seconds,
            }
        )
    return tuple(slots), rationale


def learn_order(losses, costs, points, *, size=PORTFOLIO_SIZE) -> tuple[Point, ...]:
    """Minimize mean best within-dataset rank under the fixed learner schedule."""
    return _ranked_order(losses, costs, points, size)[0]


def _finite_number(value):
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, bool)
        and isfinite(value)
    )


def _checked_trial(trial, point, index):
    position = index // len(LEARNERS)
    if (trial["trial_id"], trial["learner"], trial["phase"], trial["queue_position"]) != (
        index,
        point.learner,
        "portfolio",
        position,
    ):
        raise ValueError(f"Wrong trial dispatch order at position {index + 1}")
    if Point.from_dict(point.learner, trial["requested"]).id != point.id:
        raise ValueError(f"Wrong requested configuration at position {index + 1}")
    dispatched = Point.from_dict(point.learner, trial["dispatched"])
    if not matches_start(point.config, dispatched.config):
        raise ValueError(f"Wrong dispatched configuration at position {index + 1}")
    effective = Point.from_dict(point.learner, trial["effective"])
    if not _finite_number(trial["seconds"]) or trial["seconds"] < 0:
        raise ValueError(f"Invalid elapsed trial time at position {index + 1}")
    valid = trial["valid"] is True and _finite_number(trial["loss"])
    return {
        "trial_id": index,
        "learner": point.learner,
        "queue_position": position,
        "requested_id": point.id,
        "requested": point.params_json,
        "dispatched": dispatched.params_json,
        "effective_id": effective.id,
        "effective": effective.params_json,
        "seconds": float(trial["seconds"]),
        "valid": valid,
        "loss": float(trial["loss"]) if valid else None,
        "failure": "" if valid else "invalid validation",
    }


def _fit_fold(X, y, points, case, failure_path):
    starts = {learner: [point.config for point in points if point.learner == learner] for learner in LEARNERS}
    search = PortfolioSearch()
    started = perf_counter()
    try:
        search.run(X, y, kind=case["kind"], starts=starts, max_iter=len(points), seed=SEED)
        elapsed = perf_counter() - started
        if len(search.trial_log) != len(points):
            raise ValueError("Incomplete portfolio starting queue")
        rows = [
            {**case, "fit_seconds": elapsed, **_checked_trial(trial, point, index)}
            for index, (trial, point) in enumerate(zip(search.trial_log, points, strict=True))
        ]
    except Exception as error:
        _write_json(
            failure_path,
            {
                **case,
                "error": f"{type(error).__name__}: {error}",
                "trials": getattr(search, "trial_log", []),
            },
        )
        raise RuntimeError(f"Offline fit failed for task {case['task_id']} fold {case['fold']}") from error
    failure_path.unlink(missing_ok=True)
    return rows


def _collect_task(source, manifest, data_cache, checkpoint_dir):
    task_id, kind = source["task_id"], source["kind"]
    X, y, splits, fingerprint = load_task(task_id, data_cache, manifest=manifest)
    points = grid(kind)
    rows = []
    with threadpool_limits(limits=1):
        for fold in FOLDS:
            train, _ = splits[fold]
            case = {
                "task_id": task_id,
                "kind": kind,
                "fold": fold,
                "seed": SEED,
                "data_fingerprint": fingerprint,
                "train_rows": len(train),
            }
            path = checkpoint_dir / f"{task_id}-{fold}.json"
            saved = _read_json(path, None)
            if saved is None:
                observed = _fit_fold(
                    X.iloc[train].reset_index(drop=True),
                    y[train],
                    points,
                    case,
                    checkpoint_dir / "failed" / path.name,
                )
                _write_json(path, {"case": case, "rows": observed, "sha256": _digest(observed)})
            else:
                observed = saved["rows"]
                if saved["case"] != case or saved["sha256"] != _digest(observed):
                    raise ValueError(f"Inconsistent offline checkpoint {path}")
            rows.extend(observed)
    return rows


def _sources(manifest):
    return sorted(manifest["tasks"], key=lambda source: source["task_id"])


def _collect(manifest, data_cache, checkpoint_dir, workers):
    found = {}
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as executor:
        futures = {
            executor.submit(_collect_task, source, manifest, data_cache, checkpoint_dir): source["task_id"]
            for source in _sources(manifest)
        }
        for future in as_completed(futures):
            task_id = futures[future]
            found[task_id] = future.result()
            print(f"Verified all offline trials for task {task_id}", flush=True)
    return [row for task_id in sorted(found) for row in found[task_id]]


def _verify_rows(rows, manifest, grids):
    expected = (
        (source["task_id"], source["kind"], fold, index, point)
        for source in _sources(manifest)
        for fold in FOLDS
        for index, point in enumerate(grids[source["kind"]])
    )
    data = {}
    for (task_id, kind, fold, index, point), row in zip(expected, rows, strict=True):
        if (row["task_id"], row["kind"], row["fold"], row["seed"]) != (task_id, kind, fold, SEED):
            raise ValueError("Wrong offline case order or identity")
        fingerprint = data.setdefault(task_id, row["data_fingerprint"])
        if not fingerprint or row["data_fingerprint"] != fingerprint:
            raise ValueError(f"Data fingerprint differs between offline trials for task {task_id}")
        if not _finite_number(row["fit_seconds"]) or row["fit_seconds"] < 0 or row["train_rows"] <= 0:
            raise ValueError(f"Invalid offline fit metadata for task {task_id} fold {fold}")
        checked = _checked_trial(
            {
                **row,
                "phase": "portfolio",
                **{name: json.loads(row[name]) for name in ("requested", "dispatched", "effective")},
            },
            point,
            index,
        )
        if any(row[key] != value for key, value in checked.items()):
            raise ValueError(f"Wrong offline score or trial identity for task {task_id} fold {fold}")


def _learn(rows, manifest, build):
    grids = {kind: grid(kind) for kind in KINDS}
    _verify_rows(rows, manifest, grids)
    by_kind, decisions = {}, {}
    for kind, points in grids.items():
        cases = [row for row in rows if row["kind"] == kind]
        shape = (-1, len(FOLDS), len(points))
        losses = np.array([row["loss"] for row in cases], dtype=float).reshape(shape)
        costs = np.array([row["seconds"] for row in cases], dtype=float).reshape(shape)
        eligible = np.isfinite(losses).all(axis=(0, 1))
        retained = tuple(point for point, keep in zip(points, eligible, strict=True) if keep)
        for learner in LEARNERS:
            candidates = [point for point in retained if point.learner == learner]
            if len(candidates) < 5 or not any(point.config["n_estimators"] <= 12 for point in candidates):
                raise ValueError(f"Insufficient eligible {kind} {learner} points")
        sequence, rationale = _ranked_order(
            losses[:, :, eligible].mean(axis=1),
            costs[:, :, eligible].mean(axis=1),
            retained,
            PORTFOLIO_SIZE,
        )
        by_kind[kind] = sequence
        decisions[kind] = {
            "ineligible_ids": [point.id for point, keep in zip(points, eligible, strict=True) if not keep],
            "slots": rationale,
        }
    portfolio = Portfolio.build(
        by_kind=by_kind,
        source_manifest_sha256=manifest["sha256"],
        grid_sha256=build["grid_sha256"],
        builder_revision=build["builder_revision"],
        seed=SEED,
    )
    return portfolio, decisions


def _build_metadata(manifest, workers):
    code = [
        "benchmarks/portfolio_build.py",
        "benchmarks/portfolio_data.py",
        "benchmarks/data.py",
        "flaml_portfolio/portfolio.py",
        "flaml_portfolio/_search.py",
        "flaml_ensemble/_capture.py",
        "benchmark-constraints.txt",
    ]
    packages = ("flaml", "lightgbm", "numpy", "pandas", "scikit-learn", "scipy", "threadpoolctl", "liac-arff")
    revision = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", "benchmarks/portfolio_build.py"],
        cwd=ROOT,
        text=True,
    ).strip()
    return {
        "builder_revision": revision,
        "source_manifest_sha256": manifest["sha256"],
        "grid_sha256": grid_digest(),
        "seed": SEED,
        "folds": list(FOLDS),
        "workers": workers,
        "threads_per_worker": 1,
        "environment": {"python": platform.python_version(), "platform": platform.platform()}
        | {package: version(package) for package in packages},
        "code_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in code},
    }


def _csv_bytes(rows):
    with io.StringIO(newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return handle.getvalue().encode("utf-8")


def _csv_rows(scores):
    reader = csv.DictReader(io.StringIO(scores.decode("utf-8"), newline=""))
    if tuple(reader.fieldnames or ()) != _COLUMNS:
        raise ValueError("Unexpected offline score columns")
    rows = []
    for row in reader:
        if row["valid"] not in ("True", "False"):
            raise ValueError("Unexpected offline trial status")
        for key in ("task_id", "fold", "seed", "train_rows", "trial_id", "queue_position"):
            row[key] = int(row[key])
        for key in ("fit_seconds", "seconds"):
            row[key] = float(row[key])
        row["valid"] = row["valid"] == "True"
        row["loss"] = float(row["loss"]) if row["loss"] else None
        rows.append(row)
    return rows


def _write_scores(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _manifest(build, portfolio, decisions, rows, scores):
    return {
        "schema_version": 1,
        "build": build,
        "portfolio_sha256": portfolio.sha256,
        "scores_sha256": hashlib.sha256(scores).hexdigest(),
        "trials": len(rows),
        "failed_trials": sum(not row["valid"] for row in rows),
        "fit_seconds": sum(row["fit_seconds"] for row in rows if row["trial_id"] == 0),
        "by_kind": decisions,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=SOURCE_MANIFEST)
    parser.add_argument("--workers", type=int, choices=range(1, 4), default=3)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--output", type=Path, default=OFFLINE_DIR)
    parser.add_argument("--artifact", type=Path, default=ARTIFACT)
    parser.add_argument(
        "--replay", action="store_true", help="Rebuild the artifact from saved offline scores"
    )
    args = parser.parse_args(argv)
    sources = load_manifest(args.manifest)
    scores_path = args.output / "scores.csv"
    manifest_path = args.output / "manifest.json"

    if args.replay:
        frozen = json.loads(manifest_path.read_text(encoding="utf-8"))
        build = frozen["build"]
        if (build["source_manifest_sha256"], build["grid_sha256"], build["seed"], build["folds"]) != (
            sources["sha256"],
            grid_digest(),
            SEED,
            list(FOLDS),
        ):
            raise ValueError("Frozen offline inputs differ from the requested sources or grid")
        saved = scores_path.read_bytes()
        if hashlib.sha256(saved).hexdigest() != frozen["scores_sha256"]:
            raise ValueError("Offline score digest does not match the manifest")
        rows = _csv_rows(saved)
    else:
        for key in THREAD_ENV:
            os.environ[key] = "1"
        build = _build_metadata(sources, args.workers)
        rows = _collect(sources, args.cache, args.checkpoint_dir / _digest(build), args.workers)

    portfolio, decisions = _learn(rows, sources, build)
    scores = _csv_bytes(rows)
    manifest = _manifest(build, portfolio, decisions, rows, scores)
    if args.replay and (scores != saved or manifest != frozen):
        raise ValueError("Saved offline observations did not reproduce the frozen manifest")
    portfolio.save(args.artifact)
    if not args.replay:
        _write_scores(scores_path, scores)
        _write_json(manifest_path, manifest)
    print(f"Portfolio {portfolio.sha256} from {manifest['trials']} verified trials", flush=True)


if __name__ == "__main__":
    main()
