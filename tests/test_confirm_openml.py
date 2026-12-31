import hashlib
import json

import numpy as np
import pytest

from benchmarks import data
from benchmarks.confirm import openml


def _dataset(rows):
    return (
        "@relation mock\n"
        "@attribute case_id numeric\n"
        "@attribute date numeric\n"
        "@attribute color {red,blue}\n"
        "@attribute measurement numeric\n"
        "@attribute class {yes,no}\n"
        "@data\n" + "\n".join(rows) + "\n"
    ).encode()


def _entry(tmp_path, monkeypatch, content, **fields):
    pin = {
        "kind": "binary",
        "name": "Synthetic loader fixture",
        "dataset_id": 1,
        "origin": "test/synthetic",
        "target": "class",
        "url": "https://example.test/table",
        "data_url": "https://example.test/table.arff",
        "data_sha256": hashlib.sha256(content).hexdigest(),
        "exclude": ["case_id", "date"],
        "notes": "Synthetic fixture for the data reader.",
        **fields,
    }
    manifest = tmp_path / "openml.json"
    manifest.write_text(json.dumps({"sources": [pin]}))
    monkeypatch.setattr(openml, "_MANIFEST", manifest)
    cache = tmp_path / "relocated-cache"
    (cache / "1").mkdir(parents=True)
    (cache / "1" / "data.arff").write_bytes(content)
    return cache, pin


def test_loader_keeps_earliest_unit_and_drops_only_missing_labels(tmp_path, monkeypatch):
    content = _dataset(
        ["42,3,blue,3,no", "43,2,red,4,?", "42,1,red,1,yes", "44,5,blue,2,no", "42,1,blue,9,no"]
    )
    cache, pin = _entry(
        tmp_path,
        monkeypatch,
        content,
        source_rows=5,
        rows=2,
        first_per_unit=["case_id", "date"],
        drop_missing_target=True,
    )

    def no_fetch(*_):
        pytest.fail("cached input should require no download")

    monkeypatch.setattr(data, "_download", no_fetch)
    [(meta, features, target, folds)] = openml.build(cache)

    assert meta == pin
    assert list(features.columns) == ["color", "measurement"]
    assert features["color"].dtype.name == "category"
    assert list(features["measurement"]) == [1, 2]
    assert target.tolist() == ["yes", "no"]
    assert target.dtype.kind in {"U", "O"}
    assert folds is None


def test_published_folds_keep_row_order_and_are_checked_against_pin(tmp_path, monkeypatch):
    content = _dataset([f"{i},1,red,{i},yes" if i % 2 else f"{i},1,blue,{i},no" for i in range(20)])
    table = [
        "@relation folds",
        "@attribute type {TRAIN,TEST}",
        "@attribute rowid integer",
        "@attribute repeat integer",
        "@attribute fold integer",
        "@data",
    ]
    for fold in range(10):
        for row in range(20):
            flags = "TEST" if row // 2 == fold else "TRAIN"
            table.append(f"{flags},{row},0,{fold}")
    split = ("\n".join(table) + "\n").encode()
    cache, _ = _entry(
        tmp_path,
        monkeypatch,
        content,
        source_rows=20,
        rows=20,
        splits_url="https://example.test/splits.arff",
        splits_sha256=hashlib.sha256(split).hexdigest(),
    )
    (cache / "1" / "splits.arff").write_bytes(split)
    [(_, X, y, folds)] = openml.build(cache)
    assert list(X["measurement"]) == list(range(20))
    assert folds[0][1].tolist() == [0, 1]
    assert folds[5][1].tolist() == [10, 11]
    assert np.array_equal(y[folds[5][1]], ["no", "yes"])

    (cache / "1" / "splits.arff").write_bytes(b"corrupt")
    monkeypatch.setattr(data, "_download", lambda _: b"also corrupt")
    with pytest.raises(ValueError, match="SHA-256 differs"):
        list(openml.build(cache))
