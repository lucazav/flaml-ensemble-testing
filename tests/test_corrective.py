import numpy as np
import pytest

from flaml_ensemble import _corrective
from flaml_ensemble._capture import Fold, ValidationMetric
from flaml_ensemble._corrective import corrective_weights


def _scorer(name, targets, weights=None, classes=None):
    metric = ValidationMetric(name, classes, len(targets))
    weights = [None] * len(targets) if weights is None else weights
    metric.folds = [Fold(np.asarray(y), w, None) for y, w in zip(targets, weights)]
    return metric


def test_rmse_correction_accounts_for_weights_and_ignores_zero_mass_rows():
    metric = _scorer("rmse", [[0.0, 0.0, 0.0]], [np.array([1.0, 9.0, 0.0])])
    predictions = np.array([[1.0, 1.0, -1e8], [2.0, -1.0, 1e8]])

    weights, diagnostics = corrective_weights(predictions, metric, iterations=4, max_candidates=2)

    assert weights == pytest.approx([20 / 37, 17 / 37])
    assert diagnostics["trace"][-1]["source"] == "optimization"
    assert diagnostics["score"] == pytest.approx(metric.score(weights @ predictions))


def test_rmse_surrogate_cannot_override_true_equal_fold_score():
    metric = _scorer("rmse", [[0.0], [0.0, 0.0, 0.0]])
    predictions = np.array([[0.0, 2.0, 2.0, 2.0], [2.0, 1.5, 1.5, 1.5]])

    weights, diagnostics = corrective_weights(predictions, metric, iterations=5, max_candidates=2)

    assert weights.tolist() == [1.0, 0.0]
    assert diagnostics["score"] == 1.0
    assert diagnostics["trace"][-1]["optimizer_status"] == "success"
    assert diagnostics["trace"][-1]["optimized_score"] > diagnostics["score"]
    assert diagnostics["trace"][-1]["source"] == "unchanged"


def test_log_loss_handles_weighted_multiclass_with_missing_classes_and_row_mass():
    target = np.array([0, 1, 2])
    predicted = np.array([[[2.0, 0, 0], [0, 2.0, 0], [2.0, 0, 0]], [[0, 0, 1.0]] * 3])
    predictions = np.tile(predicted, (1, 2, 1))
    metric = _scorer(
        "log_loss", [target, target], [np.array([1.0, 1.0, 2.0]), np.array([1.0, 1.0, 6.0])], np.arange(3)
    )

    weights, diagnostics = corrective_weights(predictions, metric, iterations=5, max_candidates=2)

    assert weights == pytest.approx([3 / 13, 10 / 13], abs=1e-7)
    combined = np.tensordot(weights, predictions, axes=1)
    combined /= combined.sum(axis=1, keepdims=True)
    assert diagnostics["score"] == pytest.approx(metric.score(combined))
    assert diagnostics["trace"][-1]["source"] == "optimization"


def test_failed_optimization_can_keep_a_measured_proposal(monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("simulated numerical failure")

    monkeypatch.setattr(_corrective, "minimize", fail)
    metric = _scorer("rmse", [[0.0, 0.0]])
    predictions = np.array([[np.nan, 0], [1.0, 1.0], [-2.0, -2.0]])

    weights, diagnostics = corrective_weights(predictions, metric, iterations=3, max_candidates=2)

    assert weights.tolist() == [0.0, 0.5, 0.5]
    assert diagnostics["trace"][-1]["optimizer_status"] == "optimization_failure"
    assert diagnostics["trace"][-1]["source"] == "proposal"
    assert diagnostics["score"] == 0.5


def test_corrective_cap_and_ties_preserve_valid_original_indices():
    metric = _scorer("rmse", [[0.0, 0.0]])
    predictions = np.array([[np.nan, 0], [1.0, 1.0], [-1.0, -1.0]])

    weights, info = corrective_weights(predictions, metric, iterations=5, max_candidates=1)

    assert weights.tolist() == [0.0, 1.0, 0.0]
    assert info["indices"] == info["trajectory"] == [1]


def test_corrective_rejects_auc_explicitly():
    metric = _scorer("roc_auc", [[0, 1]], classes=np.arange(2))
    with pytest.raises(ValueError, match="supports rmse and log_loss"):
        corrective_weights(np.ones((2, 2, 2)), metric, iterations=2, max_candidates=2)
