"""Load pinned OpenML tables and public classification files for the prospective panel."""

import json
from functools import partial
from io import BytesIO
from pathlib import Path

import arff
import pandas as pd

from ..data import _read_source, _verify_checksum

MANIFEST = Path(__file__).with_suffix(".json")


def _read_table(content, source):
    if source["format"] == "csv":
        return pd.read_csv(BytesIO(content), na_values=["?"])
    if source["format"] == "arff":
        parsed = arff.loads(content.decode("utf-8-sig"))
        columns = [name for name, _ in parsed["attributes"]]
        return pd.DataFrame.from_records(parsed["data"], columns=columns)
    raise ValueError(f"Unknown table format for {source['name']}")


def _dataset(content, source):
    frame = _read_table(content, source)
    if len(frame) != source["source_rows"] or frame.columns.has_duplicates:
        raise ValueError(f"Unexpected raw rows or columns for {source['name']}")
    if "require" in source:
        column, value = source["require"]
        frame = frame.loc[frame[column] == value]
    if "require_present" in source:
        frame = frame.dropna(subset=source["require_present"])
    if "one_per" in source:
        column, order = source["one_per"]
        frame = frame.sort_values(order, kind="stable")
        units = frame[column]
        if source.get("first_word"):
            units = units.str.split().str[0]
        if units.isna().any():
            raise ValueError(f"Missing sampling unit for {source['name']}")
        frame = frame.loc[~units.duplicated()].sort_index()

    outcome = frame[source["target"]]
    if "target_map" in source:
        outcome = outcome.map(source["target_map"])
    features = frame.drop(columns=[source["target"], *source["exclude"]])
    counts = outcome.value_counts(dropna=True)
    if (
        features.shape != (source["rows"], source["features"])
        or outcome.isna().any()
        or len(counts) != source["classes"]
        or counts.min() != source["min_class_count"]
        or (source["kind"] == "binary") != (len(counts) == 2)
    ):
        raise ValueError(f"Unexpected predictor dimensions or class support for {source['name']}")
    for column in features.select_dtypes(exclude=["number", "category"]):
        features[column] = features[column].astype("category")
    return features.reset_index(drop=True), outcome.astype(str).to_numpy()


def build(folder):
    """Yield provenance, classification arrays and no prescribed folds."""
    for source in json.loads(MANIFEST.read_text(encoding="utf-8"))["sources"]:
        cache_key = str(source.get("dataset_id") or source["slug"])
        cache_path = Path(folder) / cache_key / f"data.{source['format']}"
        content = _read_source(
            cache_path,
            source["data_url"],
            partial(_verify_checksum, sha256=source["data_sha256"], md5=source.get("data_md5")),
        )
        features, target = _dataset(content, source)
        yield source, features, target, None
