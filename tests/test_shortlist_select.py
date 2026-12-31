import json

import numpy as np
import pytest

from benchmarks.shortlist.select import choose, shortlist
from benchmarks.study105.selection import select
from flaml_ensemble._capture import Fold, ValidationMetric


def _block(metric, predictions, target):
    classes = None if metric == "rmse" else np.arange(predictions.shape[2])
    scorer = ValidationMetric(metric, classes, 1)
    fold = Fold(target, None, None)
    losses = np.asarray([scorer.loss(fold, prediction) for prediction in predictions])
    return predictions, target, losses


def _constant_regression(values):
    values = np.asarray(values, dtype=float)
    return _block("rmse", np.repeat(values[:, None], 4, axis=1), np.zeros(4))


@pytest.mark.parametrize(
    ("arm", "expected"),
    [
        ("top3", [1, 2, 6]),
        ("top5", [1, 2, 3, 6, 8]),
        ("screen5", [1, 2, 3, 6, 8]),
        ("top8", [0, 1, 2, 3, 4, 5, 6, 8]),
    ],
)
def test_shortlists_use_lowest_holdout_losses_and_keep_original_ties(arm, expected):
    block = _constant_regression([0.4, 0.2, 0.1, 0.2, 0.5, 0.3, 0.1, 0.6, 0.2])
    assert shortlist(arm, "rmse", block) == expected


def test_vote_shortlist_prefers_ensemble_members_then_fills_by_individual_loss():
    block = _constant_regression([0.85, 0.8, 1, 0.82, 0.9, 0.95, 1.04, -1.05, 9])
    assert shortlist("top5", "rmse", block) == [0, 1, 3, 4, 5]
    assert shortlist("vote5", "rmse", block) == [0, 1, 3, 4, 7]


def test_vote_shortlist_breaks_equal_weights_by_loss_then_position(monkeypatch):
    block = _constant_regression([0.2, 0.7, 0.5, 0.5, 0.1, 0.25, 0.5, 0.1, 0.2])

    def stub(arm, metric, blocks):
        assert arm == "fast" and metric == "rmse" and blocks[0] is block
        return np.asarray([0, 0.16, 0.14, 0.14, 0.14, 0.14, 0.14, 0.14, 0]), {}

    monkeypatch.setattr("benchmarks.shortlist.select.select", stub)
    assert shortlist("vote5", "rmse", block) == [1, 2, 4, 5, 7]


@pytest.mark.parametrize("arm", ["top3", "top5", "top8", "screen5", "vote5"])
def test_shortlists_keep_all_trials_when_fewer_are_available(arm):
    assert shortlist(arm, "rmse", _constant_regression([0.2, 0.1])) == [0, 1]


def test_choose_preserves_pick_budget_and_reports_original_trial_indices():
    block = _constant_regression([1, 1, 1])
    indices = [7, 12, 30]
    weights, details = choose("rmse", [block], indices)
    np.testing.assert_array_equal(weights, [1 / 3] * 3)
    assert details == {
        "selected": "greedy",
        "greedy": {"trajectory": [7, 12, 30] + [7] * 12, "best_size": 3},
        "validation_loss": 1.0,
    }

    _, capped = choose("rmse", [block], indices, iterations=8)
    assert capped["greedy"]["trajectory"] == [7, 12, 30] + [7] * 5


@pytest.mark.parametrize("metric", ["rmse", "roc_auc", "log_loss"])
@pytest.mark.parametrize("arm", ["fast", "repeated"])
def test_retain_all_matches_prior_accelerated_selection(metric, arm):
    blocks = []
    rng = np.random.default_rng(42)
    for n in (17, 26, 34) if arm == "repeated" else (17,):
        if metric == "rmse":
            target = rng.normal(size=n)
            predictions = rng.normal(size=(15, n))
        else:
            classes = 2 if metric == "roc_auc" else 3
            target = np.arange(n) % classes
            predictions = rng.dirichlet(np.ones(classes), size=(15, n))
        predictions[3] = predictions[0]
        blocks.append(_block(metric, predictions, target))

    weights, details = choose(metric, blocks, list(range(15)))
    expected_weights, expected = select(arm, metric, blocks)
    np.testing.assert_array_equal(weights, expected_weights)
    assert details["validation_loss"] == expected["validation_loss"]
    assert details["greedy"]["trajectory"] == expected["greedy"]["trajectory"]
    assert details["greedy"]["best_size"] == expected["greedy"]["best_size"]
    json.dumps(details, allow_nan=False)


def test_choose_rejects_misaligned_trial_indices():
    block = _constant_regression([1, 2, 3])
    with pytest.raises(ValueError, match="one distinct original trial index"):
        choose("rmse", [block], [1, 2])
    with pytest.raises(ValueError, match="one distinct original trial index"):
        choose("rmse", [block], [1, 7, 1])
