"""Validate the frozen development sources and the tree starting-point grid."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks import data
from flaml_portfolio.portfolio import KINDS, LEARNERS, Point

ROOT = Path(__file__).resolve().parents[1]
PORTFOLIO_DIR = Path(__file__).with_name("portfolio")
SOURCE_MANIFEST = PORTFOLIO_DIR / "sources.json"
GRID_PATH = PORTFOLIO_DIR / "grid.json"
DEFAULT_CACHE = Path(".cache/portfolio/openml")
FOLDS = (0, 1, 2)
METRICS = {"binary": "roc_auc", "multiclass": "log_loss", "regression": "rmse"}
PANEL_FILES = {
    "original": "benchmarks/manifest.json",
    "validation": "benchmarks/validation_panel.json",
    "tabarena": "research/automl/overlap.csv",
}


def _digest(value):
    body = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _checked_json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if value.get("version") != 1:
        raise ValueError(f"Unsupported schema in {path}")
    if value.get("sha256") != _digest({key: item for key, item in value.items() if key != "sha256"}):
        raise ValueError(f"SHA-256 differs from the pinned checksum in {path}")
    return value


def _name(value):
    return "".join(character for character in value.casefold() if character.isalnum())


def _aliases(source):
    names = (source.get("name", ""), *source.get("aliases", ()))
    return {_name(name) for name in names if name}


def _origin(source):
    return (source.get("origin") or "").strip().casefold()


def _normalized_value(value):
    if pd.isna(value):
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return str(value).strip().casefold()


def _column_map(frame):
    counts = Counter(_name(str(column)) for column in frame.columns)
    return {_name(str(column)): column for column in frame.columns if counts[_name(str(column))] == 1}


def _projected_match(left, right):
    if left is None or right is None or not len(left) or not len(right):
        return False
    a, b = _column_map(left), _column_map(right)
    names = sorted(a.keys() & b.keys() - {""})
    if len(names) < 2:
        return False
    projections = []
    for frame, columns in ((left, a), (right, b)):
        rows = frame[[columns[name] for name in names]].itertuples(index=False, name=None)
        projections.append(Counter(tuple(_normalized_value(value) for value in row) for row in rows))
    return sum((projections[0] & projections[1]).values()) == min(len(left), len(right))


def _same_field(left, right, field):
    return bool(left.get(field)) and left[field] == right.get(field)


def _shared_source(left, right):
    for field in ("task_id", "dataset_id", "data_sha256", "data_md5"):
        if _same_field(left, right, field):
            return f"matching {field}"
    if _origin(left) and _origin(left) == _origin(right):
        return "shared original source"
    if _aliases(left) & _aliases(right):
        return "matching dataset name or alias"
    if _projected_match(left.get("features_frame"), right.get("features_frame")):
        return "matching projected feature rows"
    return None


def audit_sources(records, reserved):
    """Return decisions in input order for sources with manually established origins.

    Pass target-free DataFrames as `features_frame` to screen probable projections
    by common predictor names. Compare row multisets so duplicate rows count once per
    occurrence. The input may include accepted sources to screen for shared origins.
    """
    prior = list(reserved)
    audited = []
    for source in records:
        reason = None
        for other in prior:
            reason = _shared_source(source, other)
            if reason:
                break
        record = {key: value for key, value in source.items() if key != "features_frame"}
        if reason:
            record.update(decision="excluded", reason=reason, related_dataset_id=other.get("dataset_id"))
        elif _origin(source) in {"", "unknown", "unresolved"}:
            record.update(decision="quarantined", reason="unresolved original source")
        else:
            record.update(decision="accepted", reason="documented independent source")
            prior.append(source)
        audited.append(record)
    return audited


def _panel_identities():
    for panel, filename in PANEL_FILES.items():
        path = ROOT / filename
        if panel == "tabarena":
            with path.open(encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    yield panel, int(row["arena_task"]), int(row["arena_dataset"])
        else:
            for row in json.loads(path.read_text(encoding="utf-8"))["tasks"]:
                source = row.get("source", row)
                yield panel, source["task_id"], source["dataset_id"]


def load_manifest(path=SOURCE_MANIFEST):
    """Load a frozen manifest, checking its digest, coverage and exclusions."""
    manifest = _checked_json(path)
    for filename in PANEL_FILES.values():
        if (
            hashlib.sha256((ROOT / filename).read_bytes()).hexdigest()
            != manifest["reserved_inputs"][filename]
        ):
            raise ValueError(f"Reserved panel changed since source screening: {filename}")
    reserved = manifest["reserved"]
    frozen_ids = {(row["panel"], row.get("task_id"), row["dataset_id"]) for row in reserved}
    if not set(_panel_identities()) <= frozen_ids:
        raise ValueError("Missing reserved datasets")
    tasks = manifest["tasks"]
    if any(row["decision"] != "accepted" for row in audit_sources(tasks, reserved)):
        raise ValueError("Portfolio development sources need independent provenance")
    counts = Counter(row["kind"] for row in tasks)
    if set(counts) != set(KINDS) or any(not 5 <= number <= 10 for number in counts.values()):
        raise ValueError("Expected between five and ten development sources per problem type")
    task_ids = [row["task_id"] for row in tasks]
    decisions = manifest["screening"]
    amlb_ids = [row["task_id"] for row in decisions if row["pool"] == "amlb"]
    if len(amlb_ids) != 75 or amlb_ids != sorted(set(amlb_ids)):
        raise ValueError("Expected all 75 other AMLB tasks in ascending task ID order")
    if sorted(task_ids) != sorted(row["task_id"] for row in decisions if row["decision"] == "accepted"):
        raise ValueError("Selected tasks differ from the screening decisions")
    for row in tasks:
        if (
            row["metric"] != METRICS[row["kind"]]
            or not row["license"]
            or not row["origin_reference"]
            or not 500 <= row["rows"] <= 100_000
        ):
            raise ValueError(f"Incomplete source evidence for task {row['task_id']}")
    return manifest


def load_task(task_id, cache_dir=DEFAULT_CACHE, *, manifest=None):
    """Return features, labels, official OpenML splits and a source fingerprint."""
    if manifest is None:
        manifest = load_manifest()
    sources = {source["task_id"]: source for source in manifest["tasks"]}
    source = sources[task_id]
    cache = Path(cache_dir) / str(task_id)
    data._read_source(
        cache / "task.json",
        f"{data._API}/task/{task_id}",
        lambda raw: data._validate_task_metadata(raw, source),
    )

    def check_metadata(raw):
        data._validate_dataset_metadata(raw, source)
        if json.loads(raw)["data_set_description"].get("licence", "").strip() != source["license"]:
            raise ValueError("OpenML licence differs from the manifest")

    data._read_source(cache / "dataset.json", f"{data._API}/data/{source['dataset_id']}", check_metadata)
    raw_data = data._read_source(
        cache / "data.arff",
        source["data_url"],
        lambda raw: data._verify_checksum(raw, source["data_sha256"], source["data_md5"]),
    )
    raw_splits = data._read_source(
        cache / "splits.arff",
        source["splits_url"],
        lambda raw: data._verify_checksum(raw, source["splits_sha256"]),
    )
    X, y = data._read_dataset(raw_data, source)
    splits = data._read_splits(raw_splits, len(y))
    if source["kind"] != "regression":
        counts = Counter(map(str, y))
        if counts != source["class_counts"] or min(counts.values()) < 5:
            raise ValueError(f"Class counts differ from the manifest for task {task_id}")
        if (len(counts) == 2) != (source["kind"] == "binary"):
            raise ValueError(f"Task {task_id} has an unexpected number of classes")
        for fold in FOLDS:
            train, test = splits[fold]
            train_counts = Counter(map(str, y[train]))
            if set(train_counts) != set(counts) or min(train_counts.values()) < 2:
                raise ValueError(f"Insufficient training labels in fold {fold} of task {task_id}")
            if source["kind"] == "binary" and len(np.unique(y[test])) != 2:
                raise ValueError(f"Insufficient test labels in fold {fold} of task {task_id}")
    fingerprint = _digest({"source": source, "repeat": 0, "sample": 0, "folds": FOLDS})
    return X, y, splits, fingerprint


@lru_cache(maxsize=1)
def _grid_file():
    return _checked_json(GRID_PATH)


def grid_digest():
    """Return the canonical digest of the candidate grid."""
    return _grid_file()["sha256"]


def grid(kind):
    """Return the 24 immutable points in round-robin policy order."""
    if kind not in KINDS:
        raise ValueError(f"Unknown problem type {kind!r}")
    spec = _grid_file()
    points = []
    for count in spec["n_estimators"]:
        for profile in spec["profiles"]:
            for learner in LEARNERS:
                params = {"n_estimators": count, **profile[learner], **spec["fixed"][learner]}
                if kind != "regression":
                    params.update(spec["classification"][learner])
                points.append(Point.from_dict(learner, params))
    if len(points) != 24 or len(set(points)) != 24:
        raise ValueError("Expected 24 unique points in the grid")
    return tuple(points)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit", action="store_true", required=True, help="Verify source data and frozen evidence"
    )
    parser.add_argument("--manifest", type=Path, default=SOURCE_MANIFEST)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args(argv)
    manifest = load_manifest(args.manifest)
    for kind in KINDS:
        points = grid(kind)
        print(
            f"{kind} development sources {sum(row['kind'] == kind for row in manifest['tasks'])}, points {len(points)}"
        )
    for task in manifest["tasks"]:
        load_task(task["task_id"], args.cache, manifest=manifest)
    print(f"Development source SHA-256 {manifest['sha256']}")
    print(f"Candidate grid SHA-256 {grid_digest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
