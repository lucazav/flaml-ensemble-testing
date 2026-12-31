import hashlib
import json

import pandas as pd
import pytest

from benchmarks import data
from benchmarks.confirm import rdata


@pytest.fixture
def cached_source(tmp_path, monkeypatch):
    source = tmp_path / "rdata.json"
    content = (
        b"rownames,entity,feature,measure,remove,label\n"
        b"a,A,up,3,2000,yes\n"
        b"b,A,low,5,1994,yes\n"
        b"c,B,down,4,2010,no\n"
        b"d,C,up,0,2000,omitted\n"
        b"e,D,down,2,2000,\n"
        b"f,E,down,4,2000,no\n"
    )
    spec = {
        "name": "Synthetic source",
        "kind": "binary",
        "origin": "test/synthetic",
        "target": "label",
        "url": "https://example.test/docs",
        "data_url": "https://example.test/bytes",
        "filename": "data.csv",
        "exclude": ["entity", "remove"],
        "classes_kept": ["yes", "no"],
        "one_per": ["entity"],
        "notes": "Test the original-label and entity filters on synthetic observations.",
        "data_sha256": hashlib.sha256(content).hexdigest(),
        "rows": 3,
        "features": 2,
        "classes": 2,
        "min_class_count": 1,
    }
    source.write_text(json.dumps([spec]))
    cache = tmp_path / "chosen-cache"
    cache.mkdir()
    entry = cache / spec["filename"]
    entry.write_bytes(content)
    monkeypatch.setattr(rdata, "SOURCES", source)
    return source, cache, entry, content, spec


def test_uses_exact_cache_and_declared_source_rules(cached_source, monkeypatch):
    _, folder, _, _, spec = cached_source

    def no_network(_url):
        pytest.fail("valid cache should not need a download")

    monkeypatch.setattr(data, "_download", no_network)
    [(meta, predictors, labels, splits)] = list(rdata.build(folder))
    assert meta == spec
    assert splits is None
    assert labels.dtype.kind == "U"
    assert labels.tolist() == ["yes", "no", "no"]
    assert list(predictors.columns) == ["feature", "measure"]
    assert isinstance(predictors["feature"].dtype, pd.CategoricalDtype)
    assert predictors["measure"].tolist() == [3, 4, 4]


def test_rejects_bad_hash_without_writing_unverified_bytes(cached_source, monkeypatch):
    _, folder, entry, _, _ = cached_source
    entry.write_bytes(b"corrupt cache")
    monkeypatch.setattr(data, "_download", lambda url: b"also corrupt")
    with pytest.raises(ValueError, match="pinned checksum"):
        list(rdata.build(folder))
    assert entry.read_bytes() == b"corrupt cache"


def test_checks_class_counts_for_pinned_file(cached_source):
    source, folder, _, _, spec = cached_source
    spec["min_class_count"] = 2
    source.write_text(json.dumps([spec]))
    with pytest.raises(ValueError, match="dimensions and class support"):
        list(rdata.build(folder))
