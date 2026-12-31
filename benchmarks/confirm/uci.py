"""Load documented UCI classification sources from a checksum-pinned cache."""

import io
import json
from pathlib import Path

import arff
import numpy as np
import pandas as pd

from ..data import _read_source, _verify_checksum

MANIFEST = Path(__file__).with_suffix(".json")


def _raw_files(spec, cache):
    parts = []
    for source in spec["files"]:
        parts.append(
            _read_source(
                cache / source["filename"],
                source["url"],
                lambda raw, digest=source["sha256"]: _verify_checksum(raw, digest),
            )
        )
    _verify_checksum(b"".join(parts), spec["data_sha256"])
    return parts


def _matrix(raw):
    frame = pd.read_csv(io.BytesIO(raw), sep=r"\s+", header=None)
    frame.columns = [f"f{i}" for i in frame.columns]
    return frame


def _frame(spec, parts):
    fmt = spec["format"]
    if fmt == "arff":
        records = arff.loads(parts[0].decode("latin-1"))
        return pd.DataFrame.from_records(records["data"], columns=[name for name, _ in records["attributes"]])
    if fmt == "csv":
        return pd.read_csv(io.BytesIO(parts[0]), encoding="utf-8-sig", skipinitialspace=True)
    if fmt == "matrix":
        return pd.concat([_matrix(raw) for raw in parts], ignore_index=True)
    if fmt == "secom":
        features = _matrix(parts[0])
        labels = pd.read_csv(io.BytesIO(parts[1]), sep=r"\s+", header=None, usecols=[0])
        if len(labels) != len(features):
            raise ValueError("SECOM's separate feature and label files disagree.")
        return pd.concat([features, labels.rename(columns={0: "result"})], axis=1)
    raise ValueError(f"Unsupported UCI input format {fmt!r}")


def _prepare(spec, frame):
    target = spec["target"]
    frame.columns = frame.columns.str.strip()
    if frame.columns.has_duplicates or target not in frame or len(frame) != spec["raw_rows"]:
        raise ValueError(f"Unexpected source schema or row count for {spec['key']}")
    subject = spec.get("subject")
    if subject:
        # An encounter identifier repeated anywhere in the release can carry
        # correlated measurements across folds. Exclude every such encounter.
        frame = frame.loc[frame[subject].notna() & ~frame[subject].duplicated(keep=False)]
    response = frame[target].astype("string").str.strip()
    valid = response.notna() & response.ne("?")
    if "source_class_minimum" in spec:
        counts = response[valid].value_counts()
        valid &= response.isin(counts[counts >= spec["source_class_minimum"]].index)
    frame, response = frame.loc[valid], response.loc[valid]
    if "sample" in spec:
        size = spec["sample"]
        rows = np.sort(np.random.default_rng(2026).choice(len(frame), size=size, replace=False))
        frame, response = frame.iloc[rows], response.iloc[rows]

    available = frame.drop(columns=[target])
    features = available.drop(columns=spec["exclude"])
    if "include" in spec:
        features = features.loc[:, spec["include"]]
    for name in spec.get("numeric", ()):
        values = features[name].astype("string").str.strip()
        features[name] = pd.to_numeric(values.mask(values.eq("?")), errors="raise")
    # Treat codes such as sex and ordinal survey answers as categories when
    # the source describes them as nominal, even when CSV stored them as numbers.
    for name in set(features.select_dtypes(exclude="number").columns) | set(spec.get("categorical", ())):
        values = features[name].astype("string").str.strip()
        features[name] = values.mask(values.eq("?")).astype("category")

    features = features.reset_index(drop=True)
    labels = response.to_numpy(dtype=str)
    counts = pd.Series(labels).value_counts()
    bounds = (3, 12) if spec["kind"] == "multiclass" else (2, 2)
    if not (
        bounds[0] <= len(counts) <= bounds[1]
        and counts.min() >= 12
        and 200 <= len(labels) <= 12000
        and 1 <= features.shape[1] < 120
        and not np.isinf(features.select_dtypes(include="number").to_numpy(dtype=float)).any()
    ):
        raise ValueError(f"{spec['key']} fails the frozen panel's size or class-support checks.")
    # Keep every dropped predictor explicit in the metadata passed to the
    # independent fold preparer, including the complement of an allowlist.
    excluded = [name for name in available.columns if name not in features]
    return features, labels, excluded


def build(cache: Path):
    """Yield source metadata, a tabular classification dataset and no supplied splits."""
    specs = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for spec in specs:
        parts = _raw_files(spec, cache)
        X, y, excluded = _prepare(spec, _frame(spec, parts))
        meta = {name: spec[name] for name in ("key", "kind", "name", "origin", "target", "url", "notes")}
        meta.update(
            data_url=spec["files"][0]["url"],
            data_sha256=spec["data_sha256"],
            exclude=excluded,
            source_files=spec["files"],
        )
        yield meta, X, y, None
