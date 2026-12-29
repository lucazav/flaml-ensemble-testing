"""Audit the automatic strategy and integer member frequencies independently of fit."""

import pytest

from benchmarks.report import _verify_vote


def example():
    return {
        "metric": "rmse",
        "members": [
            {"trial_id": 3, "count": 1, "weight": 1 / 3},
            {"trial_id": 4, "count": 2, "weight": 2 / 3},
        ],
        "trajectory": [3, 4, 4, 1, 3],
        "selection_positions": 3,
        "chosen_strategy": "vote",
        "validation_scores": {"vote": 0.1, "single": 0.2},
        "scores": {"vote": 1.1, "single": 0.9, "auto": 1.1},
    }


def test_use_only_the_winning_prefix_and_ignore_outer_scores_for_decision():
    row = example()
    _verify_vote(row)
    row["scores"]["auto"] = row["scores"]["single"]
    row["chosen_strategy"] = "single"
    with pytest.raises(ValueError, match="inner validation"):
        _verify_vote(row)


def test_validate_frequencies_and_numerical_ties():
    row = example()
    row["validation_scores"]["single"] = 0.1 + 1e-16
    row["chosen_strategy"] = "single"
    row["scores"]["auto"] = row["scores"]["single"]
    _verify_vote(row)
    row["members"][0]["weight"] = 0.5
    with pytest.raises(ValueError, match="frequencies"):
        _verify_vote(row)
