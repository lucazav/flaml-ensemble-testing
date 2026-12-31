"""Load documented tabular datasets from a pinned Rdatasets revision."""

import io
import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import _read_source, _verify_checksum

SOURCES = Path(__file__).with_suffix(".json")


def build(folder: Path):
    """Yield source metadata, predictors, targets and the split marker."""
    for spec in json.loads(SOURCES.read_text(encoding="utf-8")):
        raw = _read_source(
            folder / spec["filename"],
            spec["data_url"],
            partial(_verify_checksum, sha256=spec["data_sha256"]),
        )
        target = spec["target"]
        entity = spec.get("one_per", [])
        frame = pd.read_csv(io.BytesIO(raw), index_col="rownames").dropna(subset=[target, *entity])
        for column, value in spec.get("where", {}).items():
            frame = frame.loc[frame[column].eq(value)]
        if entity:
            frame = frame.drop_duplicates(subset=entity)
        if "classes_kept" in spec:
            frame = frame.loc[frame[target].isin(spec["classes_kept"])]

        classification = spec["kind"] != "regression"
        labels = frame.pop(target).to_numpy(dtype=str if classification else float)
        predictors = frame.drop(columns=spec["exclude"]).reset_index(drop=True)
        for column in predictors.select_dtypes(exclude="number"):
            predictors[column] = predictors[column].astype("category")

        if predictors.shape != (spec["rows"], spec["features"]):
            raise ValueError(f"{spec['name']} does not match the pinned dimensions")
        if classification:
            counts = np.unique(labels, return_counts=True)[1]
            if len(counts) != spec["classes"] or int(counts.min()) != spec["min_class_count"]:
                raise ValueError(f"{spec['name']} does not match the pinned class support")
        yield spec, predictors, labels, None
