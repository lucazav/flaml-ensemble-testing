"""Verify the exploratory leave-one-dataset-out Holm family."""

from itertools import islice

import pytest

from benchmarks.adaptive.sensitivity import influence
from benchmarks.adaptive.stats import PRIMARY_CONTROLS, REGIMES


def test_influence_uses_ten_comparisons_and_drops_whole_datasets():
    rows = [
        {
            "regime": regime,
            "comparator": control,
            "arm": "adaptive",
            "key": str(i),
            "name": str(i),
            "margin_units": 2 if i == 0 else 0,
            "practical_sign": int(i == 0),
        }
        for regime in REGIMES
        for control in PRIMARY_CONTROLS
        for i in range(105)
    ]
    first = list(islice(influence(rows), 10))
    assert len(first) == 10
    assert all(r["omitted_key"] == "0" and r["net_wins_remaining"] == 0 for r in first)
    assert all(r["holm_p"] == 1.0 and r["holm_family_size"] == 10 for r in first)
    with pytest.raises(ValueError, match="Incomplete"):
        next(influence(rows[:-1]))
