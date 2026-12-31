"""Load checksum-pinned mirrors of UCI datasets for the prospective panel."""

import io
import json
from pathlib import Path

import arff
import numpy as np
import pandas as pd

from ..data import _read_source, _verify_checksum
from ..independent_multiclass import _read_xlsx

MANIFEST = Path(__file__).with_suffix(".json")


def _frame(spec, content):
    fmt = spec["format"]
    if fmt == "arff":
        dataset = arff.loads(content.decode("utf-8-sig"))
        return pd.DataFrame.from_records(dataset["data"], columns=[name for name, _ in dataset["attributes"]])
    if fmt == "xlsx":
        return _read_xlsx(content)
    if fmt == "csv":
        return pd.read_csv(io.BytesIO(content), na_values=["?"], **spec.get("read_csv", {}))
    raise ValueError(f"Unsupported UCI input format {fmt!r}")


def _prepare(spec, frame):
    frame.columns = frame.columns.str.strip()
    if frame.columns.has_duplicates or len(frame) != spec["raw_rows"]:
        raise ValueError(f"Unexpected source schema or row count for {spec['key']}")
    target = frame[spec["target"]]
    valid = target.notna()
    if spec["kind"] == "regression":
        target = pd.to_numeric(target, errors="raise")
    else:
        target = target.astype("string").str.strip()
        if "classes_kept" in spec:
            valid &= target.isin(spec["classes_kept"])

    features = frame.loc[valid].drop(columns=[spec["target"], *spec["exclude"]]).reset_index(drop=True)
    for column in set(features.select_dtypes(exclude="number")) | set(spec.get("categorical", ())):
        features[column] = features[column].astype("string").str.strip().astype("category")

    if len(features) != spec["rows"] or features.shape[1] != spec["features"]:
        raise ValueError(f"Unexpected prepared dimensions for {spec['key']}")
    if not 200 <= len(features) <= 12000 or not 1 <= features.shape[1] <= 100:
        raise ValueError(f"{spec['key']} exceeds the prospective panel's dimensions")
    if spec["kind"] == "regression":
        labels = target[valid].to_numpy(dtype=float)
        if not np.isfinite(labels).all() or np.ptp(labels) == 0:
            raise ValueError(f"Invalid regression target for {spec['key']}")
    else:
        labels = target[valid].to_numpy(dtype=str)
        _, counts = np.unique(labels, return_counts=True)
        if len(counts) != spec["classes"] or not 2 <= len(counts) <= 15 or counts.min() < 15:
            raise ValueError(f"Unsupported class data for {spec['key']}")
    return features, labels


def build(folder):
    """Yield provenance, predictors, targets and no supplied outer splits."""
    for spec in json.loads(MANIFEST.read_text(encoding="utf-8")):
        source = spec["source"]
        content = _read_source(
            Path(folder) / source["filename"],
            source["url"],
            lambda data, digest=source["sha256"]: _verify_checksum(data, digest),
        )
        features, target = _prepare(spec, _frame(spec, content))
        meta = {
            field: spec[field]
            for field in ("key", "kind", "name", "origin", "target", "url", "notes", "exclude")
        }
        meta.update(data_url=source["url"], data_sha256=source["sha256"], source_files=[source])
        yield meta, features, target, None
