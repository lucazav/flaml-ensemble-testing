"""Load documented classification datasets from a pinned Rdatasets revision."""

import io
import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import _read_source, _verify_checksum

SOURCES = Path(__file__).with_suffix(".json")


def build(cache: Path):
    """Yield source metadata, predictors, string labels and custom split marker.

    Omit rows with missing labels. Where declared, retain only the original
    classes in scope and the first record per source entity in source order.
    No predictor-duplicate rows are selected or removed by their values.
    """
    for spec in json.loads(SOURCES.read_text(encoding="utf-8")):
        raw = _read_source(
            cache / spec["filename"],
            spec["data_url"],
            partial(_verify_checksum, sha256=spec["data_sha256"]),
        )
        target = spec["target"]
        frame = pd.read_csv(io.BytesIO(raw), index_col="rownames").dropna(subset=[target])
        if "classes_kept" in spec:
            frame = frame.loc[frame[target].isin(spec["classes_kept"])]
        if "one_per" in spec:
            frame = frame.drop_duplicates(subset=spec["one_per"])
        labels = frame.pop(target).to_numpy(dtype=str)
        predictors = frame.drop(columns=spec["exclude"]).reset_index(drop=True)
        for column in predictors.select_dtypes(exclude="number"):
            predictors[column] = predictors[column].astype("category")
        counts = np.unique(labels, return_counts=True)[1]
        if (
            predictors.shape != (spec["rows"], spec["features"])
            or len(counts) != spec["classes"]
            or int(counts.min()) != spec["min_class_count"]
        ):
            raise ValueError(f"{spec['name']} does not match the pinned dimensions and class support")
        yield spec, predictors, labels, None
