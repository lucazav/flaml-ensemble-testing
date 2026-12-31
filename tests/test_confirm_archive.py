"""Integrity checks for the released independent classification experiment."""

import csv
from collections import Counter

import pytest

from benchmarks.confirm import analysis, runner, verify
from benchmarks.confirm.panel import LOCK, OUT, read


def test_released_panel_is_new_and_multiclass_first():
    frozen = read(LOCK)
    panel = frozen["manifest"]
    assert Counter(m["kind"] for m in panel.values()) == {"multiclass": 27, "binary": 9}
    assert len(frozen["prior"]) == 113
    assert len(set(frozen["screen"].values())) == len(panel)
    assert frozen["screen"].keys() == panel.keys()
    assert set(frozen["screen"].values()).isdisjoint(frozen["prior"].values())
    assert all(
        m["min_class_count"] >= 12 and m["test_rows_with_train_match"] * 10 <= m["rows"]
        for m in panel.values()
    )
    assert set(frozen["excluded"]) == {"u03", "u07"}


def test_published_clocks_and_scores_rebuild_all_tables(tmp_path, monkeypatch):
    monkeypatch.setattr(
        analysis,
        "write",
        lambda stem, rows, cols=None: analysis.stats._write_csv(
            tmp_path / (stem + ".csv"), rows, cols or list(dict.fromkeys(k for r in rows for k in r))
        ),
    )
    analysis.report()
    for stem in ("runs", "datasets", "seeds", "sources", "comparisons", "subgroups"):
        with (OUT / (stem + ".csv")).open() as archived, (tmp_path / (stem + ".csv")).open() as rebuilt:
            original, actual = list(csv.DictReader(archived)), list(csv.DictReader(rebuilt))
        assert len(original) == len(actual) > 0
        for row, expected in zip(actual, original, strict=True):
            for field, value in expected.items():
                if row[field] != value:
                    assert float(row[field]) == pytest.approx(float(value), abs=1e-12, rel=1e-12)
    plans, records = runner.audit()
    verify.evidence(records)
    assert len(list(runner.selected(plans))) == 36 * 6 * 3 * 2
    assert len([r for r in records.values() if r["trials"] == 15]) == 36 * 6 * 3
