import json

import numpy as np
import pytest
from sklearn.metrics import log_loss, roc_auc_score

from benchmarks.adaptive.errors import gains


def _block(predictions, target):
    predictions = np.asarray(predictions, dtype=float)
    return predictions, np.asarray(target), np.zeros(len(predictions))


def _assert_distributions(base, hard):
    assert base.sum() == pytest.approx(1)
    assert hard.sum() == pytest.approx(1)
    assert np.all(base > 0) and np.all(hard >= 0)


def test_squared_errors_normalize_by_pilot_mse_and_share_fractional_cutoff_ties():
    pilot = np.array([3, 2, -2, 1, 0])
    block = _block([pilot, np.zeros(len(pilot)), 2 * pilot], np.zeros(len(pilot)))
    matrix, base, hard, detail = gains("rmse", block, [1, 0, 0])

    errors = pilot**2
    expected_gain = (1 - 0.75**2) * errors / errors.mean()
    _assert_distributions(base, hard)
    np.testing.assert_array_equal(base, np.full(5, 0.2))
    np.testing.assert_array_equal(hard, [0.8, 0.1, 0.1, 0, 0])
    np.testing.assert_allclose(matrix[1], expected_gain)
    np.testing.assert_array_equal(matrix[[0, 2]], np.zeros((2, 5)))
    assert detail["pilot_error"] == pytest.approx(3.6)
    assert detail["hard_rows"] == 3
    assert detail["hard_error"] == pytest.approx(8)
    assert detail["max_gain"] == pytest.approx((base @ expected_gain + hard @ expected_gain) / 2)
    json.dumps(detail, allow_nan=False)


def test_dense_pilot_weights_are_used_before_evaluating_the_blend():
    block = _block([[2, -2], [0, 2], [0, 0]], [0, 0])
    matrix, _, hard, detail = gains("rmse", block, [0.25, 0.75, 0])
    np.testing.assert_array_equal(hard, [0, 1])
    assert detail["pilot_error"] == pytest.approx((0.5**2 + 1**2) / 2)
    assert detail["hard_error"] == 1
    np.testing.assert_allclose(matrix[2], (1 - 0.75**2) * np.array([0.25, 1]) / detail["pilot_error"])


def test_log_loss_normalizes_each_mixture_and_clips_true_class_probabilities():
    pilot = np.array([[6, 2, 0], [0, 2, 2], [5, 0, 0], [0, 0, 9]])
    alternative = np.array([[1, 1, 0], [0, 3, 1], [0, 0, 4], [4, 2, 1]])
    target = np.array([0, 1, 2, 2])
    matrix, base, hard, detail = gains("log_loss", _block([pilot, alternative], target), [1, 0])

    def row_losses(prediction):
        epsilon = np.finfo(float).eps
        normalized = prediction / prediction.sum(axis=1, keepdims=True)
        return -np.log(np.clip(normalized[np.arange(4), target], epsilon, 1 - epsilon))

    errors = row_losses(pilot)
    expected_mean = log_loss(target, pilot / pilot.sum(axis=1, keepdims=True), labels=[0, 1, 2])
    mixed = row_losses(0.75 * pilot + 0.25 * alternative)
    _assert_distributions(base, hard)
    np.testing.assert_array_equal(hard, [0, 0, 1, 0])
    np.testing.assert_allclose(matrix[1], np.maximum(errors - mixed, 0) / errors.mean())
    assert detail["pilot_error"] == pytest.approx(expected_mean)
    assert detail["hard_error"] == pytest.approx(errors[2])


def _auc_row_loss(scores, target):
    positive = target == 1
    difference = scores[positive, None] - scores[~positive]
    pair_loss = (difference < 0) + 0.5 * (difference == 0)
    loss = np.zeros(len(target))
    loss[positive] = pair_loss.mean(axis=1)
    loss[~positive] = pair_loss.mean(axis=0)
    return loss


def test_auc_matches_pair_losses_and_applies_quartiles_within_each_class():
    target = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    pilot = [0.2, 0.6, 0.6, 0.6, 0.9, 0.1, 0.6, 0.8]
    alternative = [0.05, 0.1, 0.15, 0.2, 0.3, 0.85, 0.85, 0.9]
    scores = np.asarray([pilot, alternative])
    probabilities = np.stack((1 - scores, scores), axis=2)
    matrix, base, hard, detail = gains("roc_auc", _block(probabilities, target), [1, 0])

    errors = _auc_row_loss(scores[0], target)
    mixed = _auc_row_loss(0.75 * scores[0] + 0.25 * scores[1], target)
    _assert_distributions(base, hard)
    np.testing.assert_allclose(base, [0.1] * 5 + [1 / 6] * 3)
    np.testing.assert_allclose(hard, [0, 1 / 30, 1 / 30, 1 / 30, 0.4, 0.5, 0, 0])
    np.testing.assert_array_equal(matrix[0], np.zeros(8))
    np.testing.assert_allclose(matrix[1], np.maximum(errors - mixed, 0) / (base @ errors))
    assert detail["pilot_error"] == pytest.approx(1 - roc_auc_score(target, scores[0]))
    assert detail["hard_rows"] == 5
    assert detail["hard_error"] == pytest.approx(hard @ errors)

    order = np.array([7, 0, 4, 1, 5, 6, 3, 2])
    permuted = gains("roc_auc", _block(probabilities[:, order], target[order]), [1, 0])
    np.testing.assert_allclose(permuted[0], matrix[:, order])
    np.testing.assert_allclose(permuted[1], base[order])
    np.testing.assert_allclose(permuted[2], hard[order])


@pytest.mark.parametrize(
    ("metric", "block", "band"),
    [
        ("rmse", _block([[1, 2, 3], [0, 0, 0]], [1, 2, 3]), [1 / 3, 1 / 3, 1 / 3]),
        (
            "roc_auc",
            _block([[[0.8, 0.2], [0.9, 0.1], [0.2, 0.8]], [[0, 1], [0, 1], [1, 0]]], [0, 0, 1]),
            [0.25, 0.25, 0.5],
        ),
    ],
)
def test_perfect_pilot_yields_no_gain_and_shares_hard_mass_across_all_ties(metric, block, band):
    matrix, base, hard, detail = gains(metric, block, [1, 0])
    np.testing.assert_array_equal(base, band)
    np.testing.assert_array_equal(hard, band)
    np.testing.assert_array_equal(matrix, np.zeros((2, 3)))
    assert detail == {"pilot_error": 0.0, "hard_rows": 3, "hard_error": 0.0, "max_gain": 0.0}
