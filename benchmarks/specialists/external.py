"""Nine additional public problems selected by provenance, size and task type."""

import io
import json
from pathlib import Path

import pandas as pd

from .. import data, independent_data, independent_sources

FILES = Path(__file__).with_name("sources.json")
RAW = Path(".cache/specialists/raw")
FROZEN = Path("results/specialists/large.json")


def large_panel():
    datasets = {}
    for spec in json.loads(FILES.read_text()):
        key, kind = spec["key"], spec["kind"]
        raw = data._read_source(
            RAW / spec["filename"],
            spec["data_url"],
            lambda content, spec=spec: data._verify_checksum(content, spec["data_sha256"]),
        )
        if spec["filename"] == "32":
            from ..independent_binary import _read_frame

            frame = _read_frame(raw, spec["data_url"])
        else:
            frame = pd.read_csv(io.BytesIO(raw), index_col=0)
        frame = frame.dropna(subset=[spec["target"]])
        if spec.get("classes_kept"):
            frame = frame.loc[frame[spec["target"]].isin(spec["classes_kept"])]
        y = frame.pop(spec["target"]).to_numpy()
        if kind != "regression":
            y = y.astype(str)
        frame = frame.drop(columns=spec["exclude"])
        for col in frame.select_dtypes(exclude="number"):
            frame[col] = frame[col].astype("category")
        if len(y) != spec["rows"] or len(y) < 10000:
            raise RuntimeError(f"Unexpected size for {key}")
        datasets[key] = independent_data.prepare(key, kind, spec, frame, y, None)
    previous = Path("results/independent")
    old = json.loads((previous / "frozen.json").read_text())["manifest"]
    current = {key: item[0] for key, item in datasets.items()}
    independent_data.unique([*old.values(), *current.values()])
    fingerprints = json.loads((previous / "screen.json").read_text())
    signatures = independent_sources.screen(datasets, fingerprints["prior"] | fingerprints["current"])
    content = json.dumps({"manifest": current, "screen": signatures}, sort_keys=True, allow_nan=False)
    if FROZEN.exists():
        if content != FROZEN.read_text():
            raise ValueError("External data changed")
    else:
        FROZEN.write_text(content)
    return datasets


if __name__ == "__main__":
    for key, (meta, *_) in large_panel().items():
        print(key, meta["name"], meta["rows"], meta["features"], meta["classes"])
