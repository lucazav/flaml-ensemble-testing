"""Fetch and validate the pinned OpenML datasets and official outer folds."""

import argparse
import hashlib
import io
import json
import logging
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import arff
import numpy as np
import pandas as pd
import requests

_MANIFEST = json.loads(Path(__file__).with_name("manifest.json").read_text(encoding="utf-8"))
_SOURCES = {task["task_id"]: task for task in _MANIFEST["tasks"]}
_FOLDS = tuple(_MANIFEST["split"]["folds"])
_REPEAT = _MANIFEST["split"]["repeat"]
_SAMPLE = _MANIFEST["split"]["sample"]
_API = "https://www.openml.org/api/v1/json"
_LOGGER = logging.getLogger(__name__)
TASKS = {task_id: (source["name"], source["metric"]) for task_id, source in _SOURCES.items()}
DEFAULT_CACHE = Path(".cache/openml")


def _download(url: str) -> bytes:
    for attempt in range(1, 4):
        try:
            response = requests.get(url, timeout=(10, 60))
            response.raise_for_status()
            return response.content
        except requests.RequestException as error:
            _LOGGER.warning("OpenML request attempt %d/3 for %s failed: %s", attempt, url, error)
            if attempt == 3:
                raise
            time.sleep(attempt)


def _read_source(path, url, validate):
    """Validate cached bytes, or validate and atomically cache downloaded bytes."""
    if path.exists():
        try:
            return validate(path.read_bytes())
        except (ValueError, KeyError, TypeError) as error:
            _LOGGER.warning("Refreshing invalid OpenML cache entry %s: %s", path, error)
    content = _download(url)
    try:
        value = validate(content)
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(f"OpenML source {url} failed validation: {error}") from error
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp_path = Path(file.name)
        try:
            file.write(content)
            file.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)
    return value


def _columns(value):
    if isinstance(value, str):
        return [name.strip() for name in value.split(",") if name.strip()]
    return value or []


def _validate_task_metadata(content, source):
    task = json.loads(content)["task"]
    inputs = {item["name"]: item for item in task["input"]}
    dataset = inputs["source_data"]["data_set"]
    split = inputs["estimation_procedure"]["estimation_procedure"]
    parameters = {param["name"]: param.get("value") for param in split["parameter"]}
    task_type = 2 if source["metric"] == "rmse" else 1
    if (
        int(task["task_id"]) != source["task_id"]
        or int(task["task_type_id"]) != task_type
        or int(dataset["data_set_id"]) != source["dataset_id"]
        or dataset["target_feature"] != source["target"]
        or split["type"] != "crossvalidation"
        or split["data_splits_url"] != source["splits_url"]
        or int(parameters["number_folds"]) != len(_FOLDS)
        or int(parameters["number_repeats"]) <= _REPEAT
    ):
        raise ValueError(f"Task {source['task_id']} metadata differs from the manifest")


def _validate_dataset_metadata(content, source):
    dataset = json.loads(content)["data_set_description"]
    if (
        int(dataset["id"]) != source["dataset_id"]
        or int(dataset["version"]) != source["dataset_version"]
        or dataset["name"] != source["name"]
        or dataset["format"].lower() != "arff"
        or dataset["url"] != source["data_url"]
        or dataset["md5_checksum"] != source["data_md5"]
        or _columns(dataset.get("ignore_attribute")) != source["ignore_attributes"]
        or _columns(dataset.get("row_id_attribute")) != source["row_id_attributes"]
    ):
        raise ValueError(f"Dataset {source['dataset_id']} metadata differs from the manifest")


def _verify_checksum(content, sha256, md5=None):
    if md5 is not None and hashlib.md5(content, usedforsecurity=False).hexdigest() != md5:
        raise ValueError("MD5 differs from the OpenML dataset checksum")
    if hashlib.sha256(content).hexdigest() != sha256:
        raise ValueError("SHA-256 differs from the pinned checksum")
    return content


def _read_dataset(content, source):
    dataset = arff.loads(content.decode("utf-8"))
    attributes = dataset["attributes"]
    names = [name for name, _ in attributes]
    data = pd.DataFrame.from_records(dataset["data"], columns=names)
    for name, kind in attributes:
        if isinstance(kind, list):
            data[name] = pd.Categorical(data[name], categories=kind)
    target = data.pop(source["target"])
    excluded = set(source["ignore_attributes"]) | set(source["row_id_attributes"])
    data = data.drop(columns=[name for name in names if name in excluded and name in data])
    if data.shape != (source["rows"], source["features"]):
        raise ValueError(f"Dataset {source['dataset_id']} shape differs from the manifest")
    if target.isna().any():
        raise ValueError(f"Dataset {source['dataset_id']} contains missing targets")
    if source["metric"] == "rmse":
        target = target.astype(float)
        if not np.isfinite(target).all():
            raise ValueError(f"Dataset {source['dataset_id']} contains non-finite targets")
    return data, target.to_numpy()


def _read_splits(content, rows):
    # Read the ARFF declarations separately so the CSV parser can read the split table.
    header, body = re.split(rb"(?im)^@data[ \t]*\r?\n", content, maxsplit=1)
    declarations = arff.loads((header + b"@data\n").decode("utf-8"))["attributes"]
    names = [name.lower() for name, _ in declarations]
    if set(names) not in ({"type", "rowid", "repeat", "fold"}, {"type", "rowid", "repeat", "fold", "sample"}):
        raise ValueError(f"Unexpected OpenML split columns: {names}")
    table = pd.read_csv(io.BytesIO(body), header=None, comment="%", skipinitialspace=True)
    if len(table.columns) != len(names) or len(names) != len(set(names)):
        raise ValueError("OpenML split rows do not match the ARFF declarations")
    table.columns = names
    for name in ("rowid", "repeat", "fold", "sample"):
        if name in table and not pd.api.types.is_integer_dtype(table[name]):
            raise ValueError(f"OpenML split column {name} must contain integers")
    table = table.loc[table["repeat"] == _REPEAT]
    if "sample" in table:
        table = table.loc[table["sample"] == _SAMPLE]
    if set(table["fold"]) != set(_FOLDS) or set(table["type"]) != {"TRAIN", "TEST"}:
        raise ValueError("OpenML split does not contain the expected train/test folds")
    if not table["rowid"].between(0, rows - 1).all():
        raise ValueError("OpenML split contains a row ID outside the dataset")
    splits = {}
    test_coverage = np.zeros(rows, dtype=np.int64)
    for fold in _FOLDS:
        partition = table.loc[table["fold"] == fold]
        train = partition.loc[partition["type"] == "TRAIN", "rowid"].to_numpy(dtype=np.int64)
        test = partition.loc[partition["type"] == "TEST", "rowid"].to_numpy(dtype=np.int64)
        coverage = np.bincount(np.concatenate((train, test)), minlength=rows)
        if not len(train) or not len(test) or not np.all(coverage == 1):
            raise ValueError(f"OpenML fold {fold} is not a disjoint partition of all rows")
        test_coverage[test] += 1
        splits[fold] = (train, test)
    if not np.all(test_coverage == 1):
        raise ValueError("OpenML test folds must cover every dataset row exactly once")
    return splits


def load_task(task_id: int, cache_dir: Path):
    """Return features, targets, official split indices, and a source fingerprint.

    The indices are zero-based and retain the ordering in OpenML's split file.
    Cache entries are validated on both the download path and the local read path.
    """
    source = _SOURCES[task_id]
    cache = Path(cache_dir) / str(task_id)
    _read_source(
        cache / "task.json",
        f"{_API}/task/{task_id}",
        lambda content: _validate_task_metadata(content, source),
    )
    _read_source(
        cache / "dataset.json",
        f"{_API}/data/{source['dataset_id']}",
        lambda content: _validate_dataset_metadata(content, source),
    )
    data = _read_source(
        cache / "data.arff",
        source["data_url"],
        lambda content: _verify_checksum(content, source["data_sha256"], source["data_md5"]),
    )
    split_data = _read_source(
        cache / "splits.arff",
        source["splits_url"],
        lambda content: _verify_checksum(content, source["splits_sha256"]),
    )
    X, y = _read_dataset(data, source)
    splits = _read_splits(split_data, len(y))
    identity = {"version": 1, "source": source, "split": _MANIFEST["split"]}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
    return X, y, splits, fingerprint


def main(argv=None):
    """Populate and validate the local data cache."""
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    fetch = subcommands.add_parser("fetch", help="Download and validate benchmark tasks")
    fetch.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    fetch.add_argument("--workers", type=int, default=4)
    fetch.add_argument("--tasks", type=int, choices=TASKS, nargs="+", default=list(TASKS))
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least one")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    failed = False
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(load_task, task, args.cache_dir): task for task in set(args.tasks)}
        for future in as_completed(futures):
            task = futures[future]
            try:
                X, _, splits, fingerprint = future.result()
            except Exception:
                _LOGGER.exception("OpenML task %d failed", task)
                failed = True
            else:
                _LOGGER.info(
                    "OpenML task %d %s: %d rows, %d features, %d folds, fingerprint %s",
                    task,
                    TASKS[task][0],
                    *X.shape,
                    len(splits),
                    fingerprint,
                )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
