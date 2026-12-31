import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from flaml_ensemble._capture import Fold, ValidationMetric
from flaml_ensemble._fast import _auc_loss, select_fast
from flaml_ensemble.selection import select_ensemble


def validation(metric, targets, *, classes=None, weights=None):
    scorer = ValidationMetric(metric, classes, len(targets))
    if weights is None:
        weights = [None] * len(targets)
    scorer.folds = [Fold(np.asarray(y), weight, None) for y, weight in zip(targets, weights)]
    return scorer


def reference(predictions, metric, *, iterations=12, max_candidates=50):
    return select_ensemble(
        predictions,
        metric.score,
        maximize=metric.maximize,
        iterations=iterations,
        max_candidates=max_candidates,
        classification=metric.classes is not None,
    )


def assert_parity(predictions, metric, *, iterations=12, max_candidates=50, losses=None):
    options = {"iterations": iterations, "max_candidates": max_candidates}
    result = select_fast(predictions, metric, losses=losses, **options)
    assert result == reference(predictions, metric, **options)
    return result


def test_roc_trapezoids_match_backend_for_tied_and_collinear_points():
    rng = np.random.default_rng(2026)
    target = rng.integers(2, size=47)
    probabilities = rng.integers(5, size=(12, 47)) / 4
    probabilities[0] = 0.5
    losses = [1.0 - roc_auc_score(target, positive) for positive in probabilities]
    np.testing.assert_array_equal(_auc_loss(probabilities, target), losses)


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("metric_name", ["rmse", "roc_auc", "log_loss"])
def test_unequal_folds_match_full_trajectory_and_prefix(metric_name, order):
    rng = np.random.default_rng(137)
    lengths = [7, 17, 61]
    n = sum(lengths)
    if metric_name == "rmse":
        classes = None
        target = rng.normal(size=n)
        predictions = target + rng.normal(size=(11, n))
    else:
        classes = np.arange(2 if metric_name == "roc_auc" else 4)
        target = np.resize(classes, n)
        predictions = rng.integers(0, 5, size=(11, n, len(classes))).astype(float)
        predictions[:, :, 0] += 1
        predictions /= predictions.sum(axis=2, keepdims=True)
    predictions[3] = predictions[0]
    predictions = np.array(predictions, order=order)
    original = predictions.copy()
    boundaries = np.cumsum(lengths)[:-1]
    metric = validation(metric_name, np.split(target, boundaries), classes=classes)
    losses = np.asarray(
        [
            sum(metric.loss(fold, block) for fold, block in zip(metric.folds, np.split(pred, boundaries)))
            / len(lengths)
            for pred in predictions
        ]
    )
    original_losses = losses.copy()
    assert_parity(predictions, metric, max_candidates=9)
    assert_parity(predictions, metric, max_candidates=9, losses=losses)
    np.testing.assert_array_equal(predictions, original)
    np.testing.assert_array_equal(losses, original_losses)


def test_duplicates_keep_initial_identities_and_use_one_score_per_addition(monkeypatch):
    predictions = np.full((10, 4), 0.1)
    metric = validation("rmse", [np.zeros(4)])
    expected = reference(predictions, metric, max_candidates=4)
    score = metric.score
    calls = []

    def counted(prediction):
        calls.append(prediction)
        return score(prediction)

    monkeypatch.setattr(metric, "score", counted)
    result = select_fast(predictions, metric, max_candidates=4, iterations=12)
    assert result == expected
    assert result.trajectory == (0, 1, 2, 3) + (0,) * 8
    assert len(calls) == 1 + 1 + 8  # Distinct candidate, initial prefix and eight additions.

    calls.clear()
    result = select_fast(predictions, metric, max_candidates=4, iterations=12, losses=np.full(10, 0.1))
    assert result == expected
    assert len(calls) == 1 + 8


def test_log_loss_handles_clipped_probabilities_missing_classes_and_near_ties():
    target = np.array([0, 2, 0, 2, 2, 0, 1, 1, 0, 1, 1, 0])
    probabilities = np.array([[0, 1, 0], [1, 0, 0], [0.2, 0.3, 0.5], [0.7, 0, 0.3]])
    base = np.tile(probabilities, (3, 1))
    opposing = np.tile(probabilities[:, ::-1], (3, 1))
    almost_base = base.copy()
    almost_base[3, 0] = np.nextafter(almost_base[3, 0], 1)
    predictions = np.stack((almost_base, base, opposing, (base + opposing) / 2))
    metric = validation("log_loss", [target[:6], target[6:]], classes=np.arange(3))
    assert_parity(predictions, metric)


def test_residual_products_resolve_loss_near_zero_at_a_large_offset():
    target = 2.0**45 + np.arange(11) / 8
    deviations = np.array([-8, 8, 8 + 1 / 64, -8 + 1 / 64, -13, 14])
    predictions = target + deviations[:, None]
    metric = validation("rmse", [target[:4], target[4:]])
    assert assert_parity(predictions, metric).score <= np.spacing(target.max())


def test_direct_rmse_path_for_wide_libraries():
    rng = np.random.default_rng(42)
    target = rng.uniform(-5, 5, size=17)
    predictions = rng.normal(size=(40, len(target)))
    metric = validation("rmse", [target[:5], target[5:]])
    assert_parity(predictions, metric, iterations=3)


@pytest.mark.parametrize("case", ["unsupported", "weighted", "invalid", "cached"])
def test_unsupported_or_invalid_inputs_use_existing_validation_rules(case):
    predictions = np.array([[2, 1, 8], [2, 3, 7], [5, 1, 2]], dtype=float)
    target = [2, 3, 6]
    metric = validation("rmse", [target])
    losses = None
    if case == "unsupported":
        metric = validation("mae", [target])
    elif case == "weighted":
        metric = validation("rmse", [target], weights=[np.array([2, 0, 1])])
    elif case == "invalid":
        predictions[0, 0] = np.nan
    else:
        predictions[0] = predictions[1]
        losses = [10.0, 20.0, 30.0]
    assert_parity(predictions, metric, losses=losses)


def test_zero_mass_and_negative_probability_rows_preserve_remaining_identities():
    predictions = np.array([[[0, 0], [1, 0]], [[0.8, 0.2], [0.2, 0.8]], [[1, 0], [-1, 2]]])
    metric = validation("roc_auc", [[0, 1]], classes=np.arange(2))
    assert assert_parity(predictions, metric).indices == (1,)


@pytest.mark.filterwarnings("ignore:Only one class is present in y_true")
def test_reference_handles_auc_fold_without_both_classes():
    metric = validation("roc_auc", [[0, 0]], classes=np.arange(2))
    predictions = np.array([[[0.8, 0.2], [0.2, 0.8]]])
    with pytest.raises(ValueError) as expected:
        reference(predictions, metric)
    with pytest.raises(ValueError) as actual:
        select_fast(predictions, metric, iterations=12, max_candidates=50, losses=[0.1])
    assert str(actual.value) == str(expected.value)
