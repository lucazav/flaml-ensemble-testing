import json
import pickle

import numpy as np
import pandas as pd
import pytest
from flaml.automl.model import ExtraTreesEstimator, LGBMEstimator, RandomForestEstimator
from flaml.automl.task.factory import task_factory
from scipy.sparse import csc_matrix, csr_matrix, issparse
from sklearn.datasets import make_blobs

from flaml_ensemble import _early
from flaml_ensemble._early import predict_early
from flaml_ensemble.voting import WeightedVote


class IndexedProbabilities:
    def __init__(self, probabilities, classes):
        self.probabilities = np.asarray(probabilities)
        self.classes_ = np.asarray(classes)
        self.calls = []

    def predict_proba(self, X):
        values = X.toarray() if issparse(X) else np.asarray(X)
        rows = values[:, 0].astype(int)
        self.calls.append(rows.tolist())
        return self.probabilities[rows]


@pytest.mark.parametrize("container", [np.asarray, pd.DataFrame, csr_matrix, csc_matrix])
def test_early_rows_preserve_multiclass_decisions_and_boundary_ties(monkeypatch, container):
    monkeypatch.setattr(_early, "_bounded_classifier", lambda model: True)
    light = IndexedProbabilities([[0, 1], [1, 0], [1, 0]], ["a", "c"])
    heavy = IndexedProbabilities([[0, 0, 1], [0, 1, 0], [0.19, 0.53, 0.28]], ["c", "b", "a"])
    middle = IndexedProbabilities([[1, 0, 0], [1, 0, 0], [0, 0, 1]], ["a", "b", "c"])
    vote = WeightedVote([light, heavy, middle], [1, 4, 3], classes=["a", "b", "c"])
    X = container([[2], [1], [0]])
    if isinstance(X, pd.DataFrame):
        X.index = [4, 4, -2]
    actual, stats = predict_early(vote, X)
    assert heavy.calls == middle.calls == [[2, 1, 0]]
    assert light.calls == [[1]]
    np.testing.assert_array_equal(actual, ["c", "a", "a"])
    np.testing.assert_array_equal(actual, vote.predict(X))
    np.testing.assert_array_equal(vote.predict_proba(X)[1], [0.5, 0.5, 0])
    assert stats == {"evaluated_rows": 7, "possible_rows": 9, "skipped_rows": 2, "reason": None}
    assert json.dumps(stats, allow_nan=False)


def test_roundoff_uses_original_addition_order_for_one_row(monkeypatch):
    monkeypatch.setattr(_early, "_bounded_classifier", lambda model: True)
    probabilities = [0.3742061130469399, 0.5114111928612931, 0.5765074737476237]
    estimators = [IndexedProbabilities([[p, 1 - p]], [0, 1]) for p in probabilities]
    vote = WeightedVote(
        estimators, [0.34254361133685696, 0.9437299633812282, 0.42245294631599467], classes=[0, 1]
    )
    order = np.argsort(-vote.weights)
    total = np.zeros(2)
    for i in order:
        total += vote.weights[i] * estimators[i].probabilities[0]
    assert (total / total.sum()).argmax() == 1
    X = np.array([[0]])
    labels, stats = predict_early(vote, X)
    np.testing.assert_array_equal(labels, [0])
    np.testing.assert_array_equal(labels, vote.predict(X))
    assert stats["skipped_rows"] == 0


def test_unbounded_probability_models_use_full_vote():
    leader = IndexedProbabilities([[1.0, 0.0]], [0, 1])
    unbounded = IndexedProbabilities([[0.0, 10.0]], [0, 1])
    vote = WeightedVote([leader, unbounded], [3, 1], classes=[0, 1])
    labels, stats = predict_early(vote, np.array([[0]]))
    np.testing.assert_array_equal(labels, [1])
    assert stats["skipped_rows"] == 0
    assert stats["possible_rows"] == stats["evaluated_rows"] == 2
    assert stats["reason"] == "unsupported_classifier"
    assert leader.calls == unbounded.calls == [[0]]


@pytest.mark.parametrize("container", [np.asarray, pd.DataFrame, csr_matrix])
def test_flaml_tree_vote_is_exact_after_serialization(container):
    X, y = make_blobs(n_samples=90, centers=[[-5, -5], [0, 0], [5, 5]], random_state=10)
    X = container(X)
    task = task_factory("multiclass")
    learners = [
        estimator(task=task, n_jobs=1, n_estimators=8)
        for estimator in (RandomForestEstimator, ExtraTreesEstimator, LGBMEstimator)
    ]
    for learner in learners:
        learner.fit(X, y, is_retrain=True)
    vote = pickle.loads(pickle.dumps(WeightedVote(learners, [8, 2, 1], classes=np.arange(3))))
    actual, stats = predict_early(vote, X)
    np.testing.assert_array_equal(actual, vote.predict(X))
    assert stats["reason"] is None
    assert 0 < stats["skipped_rows"] < stats["possible_rows"]


@pytest.fixture(scope="module", params=[np.asarray, pd.DataFrame, csr_matrix, csc_matrix])
def mixed_tree_vote(request):
    container = request.param

    def as_input(values):
        rows = np.asarray(values, dtype=float).reshape(-1, 1)
        if container is pd.DataFrame:
            # Even infinite category labels are passed to sklearn as finite codes.
            return pd.DataFrame(
                {
                    "value": pd.array(rows[:, 0], dtype="Float64"),
                    "category": pd.Categorical([np.inf] * len(rows), categories=[0.0, np.inf]),
                }
            )
        return container(rows)

    X = np.arange(90, dtype=float)
    y = (X > 45).astype(int)
    task = task_factory("binary")
    learners = [
        estimator(task=task, n_jobs=1, n_estimators=30)
        for estimator in (LGBMEstimator, RandomForestEstimator)
    ]
    for learner in learners:
        learner.fit(as_input(X), y, is_retrain=True)
    return WeightedVote(learners, [9, 1], classes=np.arange(2)), as_input


@pytest.mark.parametrize("value", [np.inf, -np.inf, 1e40, -1e40])
@pytest.mark.filterwarnings("ignore:overflow encountered in cast:RuntimeWarning")
def test_early_exit_preserves_sklearn_numeric_input_errors(mixed_tree_vote, value):
    vote, as_input = mixed_tree_vote
    X = as_input([value])
    with pytest.raises(ValueError, match="infinity or a value too large") as full:
        vote.predict(X)
    with pytest.raises(ValueError, match="infinity or a value too large") as early:
        predict_early(vote, X)
    assert str(early.value) == str(full.value)


def test_early_exit_keeps_valid_values_that_round_to_float32_max(mixed_tree_vote):
    vote, as_input = mixed_tree_vote
    value = np.nextafter(float(np.finfo(np.float32).max), np.inf)
    X = as_input([value, -value])
    labels, stats = predict_early(vote, X)
    np.testing.assert_array_equal(labels, vote.predict(X))
    assert stats["skipped_rows"] == 2
