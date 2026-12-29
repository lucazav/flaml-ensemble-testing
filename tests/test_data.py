import hashlib
import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from benchmarks import data

_DATASET = b"""@relation fixture
@attribute key integer
@attribute amount numeric
@attribute kind {a,b,c}
@attribute ignore integer
@attribute category {negative,positive}
@data
100,1,b,200,negative
101,?,a,201,positive
102,3,?,202,negative
103,4,a,203,positive
104,5,b,204,negative
105,6,a,205,positive
106,7,b,206,negative
107,8,a,207,positive
108,9,b,208,negative
109,10,a,209,positive
"""


def _official_splits(test_row=lambda fold: fold):
    header = (
        "@relation fixture_splits\n"
        "@attribute type {TRAIN,TEST}\n"
        "@attribute rowid numeric\n"
        "@attribute repeat numeric\n"
        "@attribute fold numeric\n"
        "@attribute sample numeric\n"
        "@data\n"
    )
    body = []
    for fold in range(10):
        body.extend(f"TRAIN,{row},0,{fold},0" for row in reversed(range(10)) if row != test_row(fold))
        body.append(f"TEST,{test_row(fold)},0,{fold},0")
    body.extend(("TEST,0,1,0,0", "TEST,0,0,0,1"))
    return (header + "\n".join(body) + "\n").encode()


def test_load_task_downloads_then_uses_verified_cache(tmp_path, monkeypatch):
    dataset_url = "https://openml.org/fixture/data.arff"
    splits_url = "https://openml.org/fixture/splits.arff"
    raw_splits = _official_splits()
    md5 = hashlib.md5(_DATASET, usedforsecurity=False).hexdigest()
    source = {
        "task_id": 1,
        "suite_id": 271,
        "name": "fixture",
        "metric": "roc_auc",
        "dataset_id": 2,
        "dataset_version": 1,
        "target": "category",
        "ignore_attributes": ["ignore"],
        "row_id_attributes": ["key"],
        "data_url": dataset_url,
        "data_md5": md5,
        "data_sha256": hashlib.sha256(_DATASET).hexdigest(),
        "splits_url": splits_url,
        "splits_sha256": hashlib.sha256(raw_splits).hexdigest(),
        "rows": 10,
        "features": 2,
    }
    task_metadata = {
        "task": {
            "task_id": "1",
            "task_type_id": "1",
            "input": [
                {"name": "source_data", "data_set": {"data_set_id": "2", "target_feature": "category"}},
                {
                    "name": "estimation_procedure",
                    "estimation_procedure": {
                        "type": "crossvalidation",
                        "data_splits_url": splits_url,
                        "parameter": [
                            {"name": "number_folds", "value": "10"},
                            {"name": "number_repeats", "value": "1"},
                        ],
                    },
                },
            ],
        }
    }
    dataset_metadata = {
        "data_set_description": {
            "id": "2",
            "version": "1",
            "name": "fixture",
            "format": "ARFF",
            "url": dataset_url,
            "md5_checksum": md5,
            "ignore_attribute": "ignore",
            "row_id_attribute": "key",
        }
    }
    responses = {
        f"{data._API}/task/1": json.dumps(task_metadata).encode(),
        f"{data._API}/data/2": json.dumps(dataset_metadata).encode(),
        dataset_url: _DATASET,
        splits_url: raw_splits,
    }
    calls = []

    def download(url):
        calls.append(url)
        return responses[url]

    monkeypatch.setitem(data._SOURCES, 1, source)
    monkeypatch.setattr(data, "_download", download)
    features, target, splits, fingerprint = data.load_task(1, tmp_path)
    assert calls == list(responses)
    assert list(features) == ["amount", "kind"]
    assert list(features["kind"].cat.categories) == ["a", "b", "c"]
    assert features["kind"].iloc[0] == "b"
    assert pd.isna(features["kind"].iloc[2])
    assert pd.isna(features["amount"].iloc[1])
    assert features["amount"].iloc[9] == 10
    assert target.tolist() == ["negative", "positive"] * 5
    assert list(splits) == list(range(10))
    for fold, (train, test) in splits.items():
        np.testing.assert_array_equal(train, [row for row in reversed(range(10)) if row != fold])
        np.testing.assert_array_equal(test, [fold])

    calls.clear()
    cached_features, cached_target, _, cached_fingerprint = data.load_task(1, tmp_path)
    assert calls == []
    pd.testing.assert_frame_equal(cached_features, features)
    np.testing.assert_array_equal(cached_target, target)
    assert cached_fingerprint == fingerprint

    (tmp_path / "1" / "data.arff").write_bytes(b"corrupted dataset")
    responses[dataset_url] = b"corrupted download"
    with pytest.raises(ValueError, match="OpenML dataset checksum"):
        data.load_task(1, tmp_path)
    assert calls == [dataset_url]
    assert (tmp_path / "1" / "data.arff").read_bytes() == b"corrupted dataset"

    calls.clear()
    responses[dataset_url] = _DATASET
    assert data.load_task(1, tmp_path)[3] == fingerprint
    assert calls == [dataset_url]


@pytest.mark.parametrize(
    ("splits", "reason"),
    [
        (_official_splits().replace(b"TRAIN,9,0,0,0", b"TRAIN,0,0,0,0"), "disjoint partition"),
        (_official_splits().replace(b"TRAIN,9,0,0,0", b"TRAIN,10,0,0,0"), "outside the dataset"),
        (_official_splits().replace(b"TRAIN,9,0,0,0", b"TRAIN,9.5,0,0,0"), "contain integers"),
        (_official_splits(test_row=lambda fold: 0), "cover every dataset row"),
    ],
)
def test_reject_invalid_official_partitions(splits, reason):
    with pytest.raises(ValueError, match=reason):
        data._read_splits(splits, 10)


def test_extension_manifest_pins_four_distinct_tasks_per_metric():
    original = {146818, 359955, 359959, 359960, 359930, 359931, 359933, 359935}
    extension = data._MANIFEST["extension_tasks"]
    assert len(extension) == len(set(extension)) == 12
    assert original.isdisjoint(extension)
    assert set(data.TASKS) == original.union(extension)
    assert Counter(data.TASKS[task][1] for task in extension) == {"roc_auc": 4, "log_loss": 4, "rmse": 4}

    dataset_ids = {data._SOURCES[task]["dataset_id"] for task in data.TASKS}
    assert len(dataset_ids) == len(data.TASKS)
    for task in extension:
        source = data._SOURCES[task]
        assert source["suite_id"] == (269 if source["metric"] == "rmse" else 271)
        assert source["rows"] >= 800 and 0 < source["features"] <= 100
        assert len(bytes.fromhex(source["data_md5"])) == 16
        assert len(bytes.fromhex(source["data_sha256"])) == len(bytes.fromhex(source["splits_sha256"])) == 32
