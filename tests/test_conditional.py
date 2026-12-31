import json
import pickle

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from flaml_ensemble._capture import Fold, ValidationMetric
from flaml_ensemble._conditional import ConditionalVote, fit_gate
from flaml_ensemble.voting import WeightedVote


class ConstantRegressor:
    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(X.shape[0], self.value)


class ConstantClassifier:
    def __init__(self, classes, probabilities):
        self.classes_ = np.asarray(classes)
        self.probabilities = probabilities

    def predict_proba(self, X):
        return np.tile(self.probabilities, (X.shape[0], 1))


def metric_with_folds(name, classes, target, boundaries=(), weights=None):
    groups = np.split(target, boundaries)
    fold_weights = [None] * len(groups) if weights is None else np.split(weights, boundaries)
    metric = ValidationMetric(name, classes, len(groups))
    metric.folds = [Fold(y, weight, None) for y, weight in zip(groups, fold_weights)]
    return metric


@pytest.mark.parametrize("container", [np.asarray, pd.DataFrame, csr_matrix])
def test_gate_learns_smooth_specialization_and_is_batch_stable(container):
    x = np.linspace(-2, 2, 180)
    data = np.column_stack((x, np.sin(x)))
    target = np.tanh(x)
    frames = [container(data[:33]), container(data[33:])]
    metric = metric_with_folds("rmse", None, target, boundaries=[33], weights=1 + (x > 0))
    predictions = np.stack((np.full(len(x), -1.0), np.ones(len(x))))
    gate, details = fit_gate(predictions, metric, [0.5, 0.5], frames, container(data), penalty=0.1, seed=42)
    assert gate is not None, details
    assert details["applied"]
    assert details["optimized_metric"] == "mse"
    assert details["cross_fitted_score"] < details["base_score"]
    assert details["fitted_score"] == metric.score(gate.validation_prediction(predictions, frames))
    json.dumps(details, allow_nan=False)

    vote = ConditionalVote(WeightedVote([ConstantRegressor(-1), ConstantRegressor(1)], [1, 1]), gate)
    X = container(data)
    weights = vote.row_weights(X)
    np.testing.assert_allclose(weights.sum(axis=1), 1)
    assert np.all(weights > 0)
    changes = np.diff(weights[:, 1])
    assert np.all(changes > 0)
    assert changes.max() < 0.02
    assert weights[-1, 1] - weights[0, 1] > 0.35
    whole = vote.predict(X)
    rowwise = np.concatenate([vote.predict(container(data[i : i + 1])) for i in range(len(x))])
    np.testing.assert_array_equal(whole, rowwise)
    np.testing.assert_array_equal(whole, pickle.loads(pickle.dumps(vote)).predict(X))
    assert all(value.shape[0] != len(x) for value in vars(gate.reference).values())


def test_classification_gate_preserves_class_order_and_missing_model_classes():
    x = np.linspace(-2, 2, 180)
    X = pd.DataFrame({"signal": x, "group": pd.Categorical(np.where(x < 0, "a", "b"))})
    X.iloc[10:20, 1] = None
    target = np.digitize(x, [-0.5, 0.5])
    classes = np.arange(3)
    metric = metric_with_folds("log_loss", classes, target, boundaries=[65])
    vote = WeightedVote(
        [ConstantClassifier([1, 0], [0.36, 0.64]), ConstantClassifier([2, 1], [0.64, 0.36])],
        [0.5, 0.5],
        classes=classes,
    )
    predictions = np.stack([np.tile(row, (len(X), 1)) for row in [[0.64, 0.36, 0], [0, 0.36, 0.64]]])
    frames = [X.iloc[:65], X.iloc[65:]]
    gate, details = fit_gate(predictions, metric, vote.weights, frames, X, penalty=0.1, seed=42)
    assert gate is not None, details
    assert details["cross_fitted_score"] < details["base_score"]
    conditional = ConditionalVote(vote, gate)
    probabilities = conditional.predict_proba(X)
    np.testing.assert_array_equal(probabilities, gate.validation_prediction(predictions, frames))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    np.testing.assert_array_equal(conditional.predict(X), classes[probabilities.argmax(axis=1)])
    assert probabilities[0, 0] > probabilities[-1, 0]
    assert probabilities[0, 2] < probabilities[-1, 2]
    np.testing.assert_array_equal(conditional.predict_proba(X.iloc[0:1]), probabilities[:1])


def test_gate_rejects_an_unchanged_score_and_handles_a_single_member():
    X = np.linspace(-1, 1, 80)[:, None]
    target = np.zeros(len(X))
    metric = metric_with_folds("rmse", None, target)
    predictions = np.stack((np.ones(len(X)), -np.ones(len(X))))
    gate, diagnostics = fit_gate(predictions, metric, [0.5, 0.5], [X], X, penalty=0.1, seed=42)
    assert gate is None
    assert diagnostics["reason"] == "no measurable cross-fitted validation gain"
    assert diagnostics["cross_fitted_score"] == diagnostics["base_score"] == 0

    gate, diagnostics = fit_gate(predictions[:1], metric, [1.0], [X], X, penalty=0.1, seed=42)
    assert gate is None
    assert "two active members" in diagnostics["reason"]


def test_gate_falls_back_with_insufficient_class_examples():
    X = np.arange(40, dtype=float)[:, None]
    target = np.r_[np.zeros(39, dtype=int), 1]
    metric = metric_with_folds("log_loss", np.arange(2), target)
    predictions = np.stack((np.tile([0.75, 0.25], (40, 1)), np.tile([0.5, 0.5], (40, 1))))
    gate, diagnostics = fit_gate(predictions, metric, [0.5, 0.5], [X], X, penalty=0.1, seed=42)
    assert gate is None
    assert "examples per class" in diagnostics["reason"]
