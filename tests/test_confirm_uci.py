import hashlib
import json

import pandas as pd
import pytest

from benchmarks import data
from benchmarks.confirm import uci


def _register(monkeypatch, tmp_path, spec, raw_files):
    cache = tmp_path / "uci-cache"
    cache.mkdir()
    spec["data_sha256"] = hashlib.sha256(b"".join(raw_files.values())).hexdigest()
    spec["files"] = []
    for filename, raw in raw_files.items():
        (cache / filename).write_bytes(raw)
        spec["files"].append(
            {
                "filename": filename,
                "url": f"https://example.test/{filename}",
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    manifest = tmp_path / "uci.json"
    manifest.write_text(json.dumps([spec]), encoding="utf-8")
    monkeypatch.setattr(uci, "MANIFEST", manifest)
    monkeypatch.setattr(data, "_download", lambda url: pytest.fail(f"Unexpected download from {url}"))
    return cache


def _metadata(kind, target, count, source_format):
    return {
        "key": "toy-uci",
        "kind": kind,
        "name": "Synthetic loader fixture",
        "origin": "test/synthetic-loader-fixture",
        "target": target,
        "raw_rows": count,
        "format": source_format,
        "exclude": [],
        "url": "https://example.test/documentation",
        "notes": "Synthetic fixture for cache and table checks.",
    }


def test_build_preserves_duplicate_predictors_but_excludes_repeat_subjects(monkeypatch, tmp_path):
    count = 240
    table = pd.DataFrame(
        {
            "subject": range(count),
            "measurement": range(count),
            "group": ["observed"] * count,
            "post": ["not at baseline"] * count,
            "class": ["abc"[i % 3] for i in range(count)],
        }
    )
    table.loc[1, "subject"] = table.loc[0, "subject"]
    table.loc[3, "measurement"] = table.loc[2, "measurement"]
    spec = _metadata("multiclass", "class", count, "csv")
    spec.update(subject="subject", exclude=["subject", "post"])
    cache = _register(monkeypatch, tmp_path, spec, {"table.csv": table.to_csv(index=False).encode()})
    ((meta, x, y, splits),) = uci.build(cache)
    assert splits is None
    assert len(x) == len(y) == count - 2
    assert y.dtype.kind == "U"
    assert meta["exclude"] == ["subject", "post"]
    assert meta["data_sha256"] == spec["data_sha256"]
    assert x.duplicated(keep=False).sum() == 2
    assert isinstance(x["group"].dtype, pd.CategoricalDtype)
    assert not x["measurement"].isin([0, 1]).any()


def test_separated_measurements_and_labels_use_both_raw_pins(monkeypatch, tmp_path):
    count = 220
    spec = _metadata("binary", "result", count, "secom")
    spec["include"] = ["f0", "f2"]
    raw_files = {
        "sensors.data": "".join(f"{i} {i + 1} {i + 2}\n" for i in range(count)).encode(),
        "labels.data": "".join(f"{1 if i % 2 else -1} synthetic-timestamp\n" for i in range(count)).encode(),
    }
    cache = _register(monkeypatch, tmp_path, spec, raw_files)
    ((meta, x, y, _),) = uci.build(cache)
    assert x.columns.tolist() == ["f0", "f2"]
    assert x.iloc[0].tolist() == [0, 2]
    assert y[:4].tolist() == ["-1", "1", "-1", "1"]
    assert meta["exclude"] == ["f1"]
    assert [file["filename"] for file in meta["source_files"]] == list(raw_files)

    manifest = json.loads(uci.MANIFEST.read_text(encoding="utf-8"))
    manifest[0]["data_sha256"] = "0" * 64
    uci.MANIFEST.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="pinned checksum"):
        list(uci.build(cache))
