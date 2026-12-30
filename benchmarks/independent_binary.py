"""Acquire the frozen binary-classification inputs for independent validation."""

import io
import json
import re
from pathlib import Path

import arff
import numpy as np
import pandas as pd

from . import data

SOURCES = Path(__file__).with_suffix(".json")


def _read_frame(content, url):
    if url.endswith(".csv"):
        return pd.read_csv(io.BytesIO(content))
    dataset = arff.loads(content.decode("utf-8-sig"))
    attributes = dataset["attributes"]
    frame = pd.DataFrame.from_records(dataset["data"], columns=[name for name, _ in attributes])
    for name, kind in attributes:
        if isinstance(kind, list):
            frame[name] = pd.Categorical(frame[name], categories=kind)
    return frame


def _read_folds(content):
    header, body = re.split(rb"(?im)^@data[ \t]*\r?\n", content, maxsplit=1)
    declarations = arff.loads((header + b"@data\n").decode("utf-8"))["attributes"]
    columns = [name.lower() for name, _ in declarations]
    required = {"type", "repeat", "fold", "rowid"}
    if len(columns) != len(set(columns)) or set(columns) not in (required, required | {"sample"}):
        raise ValueError(f"Unexpected OpenML split columns: {columns}")
    table = pd.read_csv(io.BytesIO(body), header=None, names=columns, comment="%", skipinitialspace=True)
    for column in set(columns) - {"type"}:
        if not pd.api.types.is_integer_dtype(table[column]):
            raise ValueError(f"Noninteger split field: {column}")
    table = table[table["repeat"] == 0]
    if "sample" in table:
        table = table[table["sample"] == 0]
    if set(table["type"]) != {"TRAIN", "TEST"} or set(table["fold"]) != set(range(10)):
        raise ValueError("OpenML split file does not describe ten train and test partitions")
    return {
        int(fold): tuple(
            partition.loc[partition["type"] == kind, "rowid"].to_numpy(dtype=np.int64)
            for kind in ("TRAIN", "TEST")
        )
        for fold, partition in table.groupby("fold", sort=True)
    }


def _read_archive_file(folder, url, checksum, stem):
    return data._read_source(
        folder / f"{stem}{Path(url).suffix}", url, lambda raw: data._verify_checksum(raw, checksum)
    )


def build(cache: Path):
    """Yield the pinned binary frames, targets and available official folds."""
    for source in json.loads(SOURCES.read_text(encoding="utf-8")):
        folder = cache / source["name"]
        url = source["data_url"]
        X = _read_frame(_read_archive_file(folder, url, source["data_sha256"], "data"), url)
        if "additional_data" in source:
            extra = source["additional_data"]
            url = extra["url"]
            rest = _read_frame(_read_archive_file(folder, url, extra["sha256"], "data-extra"), url)
            X = pd.concat([X, rest], ignore_index=True)
        y = X.pop(source["target"])
        X = X.drop(columns=source.get("excluded_predictors", []))
        counts = y.value_counts()
        observed_counts = counts[counts > 0]
        if y.isna().any() or len(observed_counts) != 2 or observed_counts.min() < 15:
            raise ValueError(f"Invalid target for {source['name']}")
        splits = None
        if "splits_url" in source:
            splits = _read_folds(
                _read_archive_file(folder, source["splits_url"], source["splits_sha256"], "splits")
            )
        yield source, X, y.to_numpy(), splits
