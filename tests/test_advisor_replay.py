"""Cross-checks against the archived scores of the three raw votes."""

import pandas as pd
import pytest

from benchmarks import advisor_replay


def test_rule_uses_task_and_pick_uses_inner_scores_even_when_outer_scores_disagree():
    paired = pd.DataFrame(
        {
            "metric": ["roc_auc", "rmse", "log_loss"],
            "cfo": [0.5, 1, 0.6],
            "three": [0.6, 2, 0.5],
            "six": [0.7, 3, 0.4],
            "cfo_validation_vote": [0.7, 5, 0.2],
            "three_validation_vote": [0.6, 1, 0.2],
            "six_validation_vote": [0.5, 3, 0.3],
        }
    )
    rule, pick = advisor_replay.choices(paired)
    assert list(rule) == ["three", "six", "three"]
    assert list(pick) == ["cfo", "three", "cfo"]


def test_primary_replay_counts_once_per_task_and_charges_all_three_searches():
    primary = advisor_replay.replay()["Later 2×"]
    assert primary["rule_cfo"] == "8/1/0"
    assert primary["rule_three"] == "3/6/0"
    assert primary["rule_six"] == "4/5/0"
    assert primary["rule_cfo_large"] == "1/8/0"
    assert primary["by_seed"] == ["6/0/3", "8/0/1", "8/1/0"]
    assert primary["rule_seconds"] == pytest.approx(643.73, abs=0.005)
    assert primary["pick_seconds"] == pytest.approx(1928.48, abs=0.01)
    assert primary["pick_rule"] == "4/5/0"
