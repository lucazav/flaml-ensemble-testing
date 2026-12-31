import json

import numpy as np
import pytest

from flaml_ensemble._bootstrap import bootstrap_selection_bias, bootstrap_weights
from flaml_ensemble._capture import Fold, ValidationMetric
from flaml_ensemble.selection import select_ensemble


def _metric(name, arrays, weights=None, classes=None):
    scorer = ValidationMetric(name, classes, len(arrays))
    weights = [None] * len(arrays) if weights is None else weights
    start = 0
    for y, weight in zip(arrays, weights):
        end = start + len(y)
        scorer.folds.append(Fold(np.asarray(y), weight, np.arange(start, end)))
        start = end
    return scorer


def test_bootstrap_paired_row_draws_retain_folds_indices_weights_and_zeros():
    metric = _metric("rmse", [range(4), range(4, 9)], [np.array([1, 2, 3, 0]), np.arange(1, 6)])
    predictions = np.stack([np.arange(9) + 1, np.arange(9) - 2, np.arange(9) + 8])
    draws = []

    def selector(matrix, sample):
        assert sample.n_folds == 2
        for original, fold in zip(metric.folds, sample.folds):
            local = fold.index - original.index[0]
            assert len(local) == len(original.target)
            np.testing.assert_array_equal(fold.weight, original.weight[local])
            np.testing.assert_array_equal(fold.target, original.target[local])
        indices = np.concatenate([fold.index for fold in sample.folds])
        np.testing.assert_array_equal(matrix, predictions[:, indices])
        selected = int(indices[0] % 2)
        draws.append((indices, selected))
        return np.eye(3)[selected]

    weights, info = bootstrap_weights(predictions, metric, repeats=20, seed=7, selector=selector)
    expected = np.eye(3)[[selected for _, selected in draws]]
    np.testing.assert_allclose(weights, expected.mean(axis=0))
    np.testing.assert_allclose(info["weight_std"], expected.std(axis=0))
    assert info["inclusion_frequencies"] == pytest.approx(weights)
    assert weights[2] == 0.0
    assert info["valid_repeats"] == 20
    assert info["valid_oob_repeats"] > 0

    covered, scored = set(), set()
    expected_scores = []
    for indices, selected in draws:
        excluded = set(range(9)) - set(indices)
        covered.update(excluded)
        if excluded.intersection(range(3)) and excluded.intersection(range(4, 9)):
            scored.update(excluded)
            expected_scores.append(1.0 if selected == 0 else 2.0)
        else:
            expected_scores.append(None)
    assert info["oob_scores"] == expected_scores
    assert info["oob_coverage"] == len(covered) / 9
    assert info["scored_oob_coverage"] == len(scored) / 9
    assert info["oob_mean_score"] == np.mean([score for score in expected_scores if score is not None])
    repeat_weights, repeat_info = bootstrap_weights(
        predictions, metric, repeats=20, seed=7, selector=selector
    )
    np.testing.assert_array_equal(weights, repeat_weights)
    assert repeat_info == info
    json.dumps(info, allow_nan=False)


def test_bootstrap_stratifies_and_reports_absent_oob_class():
    metric = _metric("roc_auc", [[0, 0, 0, 1], [1, 0, 0, 0]], classes=np.arange(2))
    positive = np.concatenate([fold.target for fold in metric.folds]) * 0.8 + 0.1
    predictions = np.stack([np.c_[1 - positive, positive], np.c_[positive, 1 - positive]])

    def selector(_, sample):
        for original, fold in zip(metric.folds, sample.folds):
            np.testing.assert_array_equal(original.target, fold.target)
        return [1.0, 0.0]

    weights, info = bootstrap_weights(predictions, metric, repeats=24, seed=2, selector=selector)

    assert weights.tolist() == [1.0, 0.0]
    assert info["valid_repeats"] == 24
    assert info["valid_oob_repeats"] == 0
    assert info["oob_mean_score"] is None
    assert info["oob_coverage"] == 0.75
    assert info["scored_oob_coverage"] == 0
    assert info["skipped_oob_repeats"]["missing_binary_class"] > 0


def test_bootstrap_does_not_revive_a_candidate_with_an_invalid_row():
    metric = _metric("rmse", [np.zeros(6)])
    predictions = np.array([[np.nan, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]])

    def selector(matrix, sample):
        selected = select_ensemble(matrix, sample.score, maximize=False, iterations=2)
        assert selected.indices == (1,)
        return [0.0, 1.0]

    weights, info = bootstrap_weights(predictions, metric, repeats=10, seed=4, selector=selector)

    assert weights.tolist() == [0.0, 1.0]
    assert info["score"] == 1.0
    assert not np.isnan(predictions[0, 1:]).any()


def test_bootstrap_falls_back_when_every_resample_is_degenerate():
    metric = _metric("r2", [[0.0, 1.0]])
    predictions = np.array([[0.0, 1.0]])

    weights, info = bootstrap_weights(predictions, metric, repeats=1, seed=0, selector=lambda *_: [1.0])

    assert weights.tolist() == [1.0]
    assert info["fallback"] == "no_valid_bootstrap_draws"
    assert info["valid_repeats"] == 0
    assert info["valid_oob_repeats"] == 0
    assert info["inclusion_frequencies"] == [None]
    assert info["skipped_repeats"] == {"too_few_distinct_rows": 1}
    assert info["score"] == 1.0


def test_bootstrap_detects_selector_contract_failure():
    metric = _metric("rmse", [np.arange(8)])
    with pytest.raises(ValueError, match="unit mass"):
        bootstrap_weights(np.ones((2, 8)), metric, repeats=4, seed=0, selector=lambda *_: [1.0, 1.0])


def test_selection_bias_chooses_independently_per_draw_and_scores_excluded_rows():
    metric = _metric("rmse", [np.zeros(4)])
    predictions = np.array([[0.0, 0.0, 2.0, 2.0], [2.0, 2.0, 0.0, 0.0], [1.1] * 4])
    repeats = 30
    rng = np.random.default_rng(42)
    choices, scores = [], []
    for _ in range(repeats):
        draw = rng.choice(4, size=4, replace=True)
        excluded = np.setdiff1d(np.arange(4), draw)
        chosen = np.square(predictions[:, draw]).mean(axis=1).argmin()
        choices.append(chosen)
        scores.append(
            float(np.sqrt(np.square(predictions[chosen, excluded]).mean())) if len(excluded) else None
        )

    info = bootstrap_selection_bias(*predictions, metric, repeats=repeats, seed=42)

    assert info["selection_counts"] == dict(zip(("single", "vote", "stack"), np.bincount(choices).tolist()))
    assert info["apparent_procedure"] == "stack"
    assert info["apparent_score"] == 1.1
    assert info["oob_scores"] == scores
    assert info["optimism"] == pytest.approx(info["oob_mean_score"] - info["apparent_score"])
    assert info["optimism"] > 0
    json.dumps(info, allow_nan=False)


def test_selection_bias_uses_natural_direction_and_stable_ties():
    target = np.tile([0, 1], 6)
    metric = _metric("accuracy", [target], classes=np.arange(2))
    correct = np.eye(2)[target]
    wrong = np.eye(2)[1 - target]
    info = bootstrap_selection_bias(correct, correct, wrong, metric, repeats=8, seed=1)

    assert info["apparent_scores"] == {"single": 1.0, "vote": 1.0, "stack": 0.0}
    assert info["selection_counts"] == {"single": 8, "vote": 0, "stack": 0}
    assert info["oob_mean_score"] == 1.0
    assert info["optimism"] == 0.0
