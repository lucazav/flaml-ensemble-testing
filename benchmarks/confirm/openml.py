"""Load pinned OpenML tables and published folds without fitting any estimators."""

import json
from functools import partial
from pathlib import Path

import arff
import pandas as pd

from ..data import _read_source, _read_splits, _verify_checksum

_MANIFEST = Path(__file__).with_suffix(".json")


def _dataset(content, source):
    parsed = arff.loads(content.decode("utf-8-sig"))
    names = [name for name, _ in parsed["attributes"]]
    frame = pd.DataFrame.from_records(parsed["data"], columns=names)
    if len(frame) != source["source_rows"] or len(set(names)) != len(names):
        raise ValueError(f"Unexpected raw rows or columns for {source['name']}")

    if source.get("first_per_unit"):
        unit, time = source["first_per_unit"]
        if frame[[unit, time]].isna().any().any():
            raise ValueError(f"Missing unit or time for {source['name']}")
        frame = frame.sort_values(time, kind="stable").drop_duplicates(unit).sort_index()
    if source.get("drop_missing_target", False):
        frame = frame.loc[frame[source["target"]].notna()].copy()
    target = frame.pop(source["target"])
    features = frame.drop(columns=source["exclude"])
    if len(features) != source["rows"] or target.isna().any():
        raise ValueError(f"Unexpected row count or missing targets for {source['name']}")
    for name in features.select_dtypes(exclude=["number", "category"]).columns:
        features[name] = features[name].astype("category")
    return features.reset_index(drop=True), target.astype(str).to_numpy()


def build(cache: Path):
    """Yield provenance, classification arrays and optional OpenML fold partitions."""
    sources = json.loads(_MANIFEST.read_text(encoding="utf-8"))["sources"]
    for source in sources:
        folder = cache / str(source["dataset_id"])
        content = _read_source(
            folder / "data.arff",
            source["data_url"],
            partial(_verify_checksum, sha256=source["data_sha256"]),
        )
        X, y = _dataset(content, source)
        splits = None
        if "splits_url" in source:
            if source["rows"] != source["source_rows"]:
                raise ValueError(f"Published split indices require the original rows for {source['name']}")
            content = _read_source(
                folder / "splits.arff",
                source["splits_url"],
                partial(_verify_checksum, sha256=source["splits_sha256"]),
            )
            splits = _read_splits(content, len(X))
        yield source, X, y, splits
