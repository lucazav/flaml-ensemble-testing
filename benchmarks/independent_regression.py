"""Load the 20 independently sourced regression datasets for the frozen study."""

import io
import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from . import data

SOURCES = Path(__file__).with_suffix(".json")


def _read_csv(raw, source):
    frame = pd.read_csv(io.BytesIO(raw))
    target = frame.pop(source["target"]).to_numpy(dtype=float)
    frame = frame.drop(columns=list(source["excluded_predictors"]))
    for column in source["categorical_predictors"]:
        frame[column] = frame[column].astype("category")
    if set(frame) != set(frame.select_dtypes(include=["number", "category"])):
        raise ValueError(f"Undeclared categorical predictor in {source['name']}")
    return frame, target


def build(cache: Path):
    """Yield provenance, predictors, targets and official splits when available."""
    sources = json.loads(SOURCES.read_text(encoding="utf-8"))
    for source in sources:
        directory = cache / source["name"]
        openml = "dataset_id" in source
        filename = "data.arff" if openml else "data.csv"
        raw = data._read_source(
            directory / filename,
            source["data_url"],
            partial(data._verify_checksum, sha256=source["data_sha256"], md5=source.get("data_md5")),
        )
        if openml:
            frame, target = data._read_dataset(
                raw,
                source
                | {
                    "metric": "rmse",
                    "ignore_attributes": list(source["excluded_predictors"]),
                    "row_id_attributes": [],
                },
            )
        else:
            frame, target = _read_csv(raw, source)
        if frame.shape != (source["rows"], source["features"]) or not np.isfinite(target).all():
            raise ValueError(f"Unexpected shape or invalid responses in {source['name']}")
        splits = None
        if "splits_url" in source:
            raw_splits = data._read_source(
                directory / "splits.arff",
                source["splits_url"],
                partial(data._verify_checksum, sha256=source["splits_sha256"]),
            )
            splits = data._read_splits(raw_splits, len(target))
        yield source, frame, target, splits
