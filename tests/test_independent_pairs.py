"""Descriptive pair table should preserve direction and timing restrictions."""

import pytest

from benchmarks.independent_pairs import describe


def test_loss_is_relative_to_reference_and_time_excludes_slow_tasks():
    records = [
        {"metric": "log_loss", "candidate": 0.989, "reference": 1.0, "seconds": 1.0, "baseline_s": 1.0},
        {"metric": "log_loss", "candidate": 1.009, "reference": 1.0, "seconds": 1.0, "baseline_s": 1.0},
        {"metric": "log_loss", "candidate": 1.1, "reference": 1.0, "seconds": 1.06, "baseline_s": 1.0},
    ]
    timed = describe(records, "t2")
    assert timed["full"] == "1/1/1" and timed["qualified"] == "1/1/0"
    assert timed["qualified_median_gain"] == pytest.approx(0.001)
    assert timed["qualified_seconds_ratio"] == 1.0
    fixed = describe(records, "n15")
    assert fixed["qualified"] == "1/1/1"
    assert fixed["qualified_seconds_ratio"] == pytest.approx(1.02)
    assert describe([], "n15")["qualified_median_gain"] is None
