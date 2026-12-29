import pickle

import numpy as np
import pytest

from flaml_ensemble.voting import WeightedVote, aligned_proba


class FixedEstimator:
    def __init__(self, predictions, classes=None):
        self.predictions = np.asarray(predictions)
        if classes is not None:
            self.classes_ = np.asarray(classes)

    def predict_proba(self, X):
        return self.predictions

    def predict(self, X):
        return self.predictions


def test_aligns_permuted_columns_and_zero_pads_missing_classes():
    estimator = FixedEstimator([[0.8, 0.2], [0.4, 0.6]], ["dog", "ant"])
    X = np.zeros((2, 1))
    probabilities = aligned_proba(estimator, X, ["ant", "bee", "dog"])
    np.testing.assert_allclose(probabilities, [[0.2, 0, 0.8], [0.6, 0, 0.4]])
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)


def test_weighted_classification_and_canonical_ties_survive_serialization():
    X = np.zeros((2, 1))
    estimators = [
        FixedEstimator([[0.75, 0.25], [0.25, 0.75]], ["dog", "ant"]),
        FixedEstimator([[1.0], [1.0]], ["ant"]),
    ]
    vote = WeightedVote(estimators, [2, 1], classes=["ant", "dog", "bee"])
    vote = pickle.loads(pickle.dumps(vote))
    np.testing.assert_array_equal(vote.classes_, ["ant", "dog", "bee"])
    np.testing.assert_allclose(vote.predict_proba(X), [[0.5, 0.5, 0], [5 / 6, 1 / 6, 0]])
    np.testing.assert_array_equal(vote.predict(X), ["ant", "ant"])


def test_class_metadata_permutation_leaves_predictions_unchanged():
    X = np.zeros((2, 1))
    canonical = ["dog", "ant", "bee"]
    first = FixedEstimator([[0.2, 0.1, 0.7], [0.5, 0.1, 0.4]], ["ant", "bee", "dog"])
    second = FixedEstimator([[0.7, 0.2, 0.1], [0.4, 0.5, 0.1]], canonical)
    first_vote = WeightedVote([first], [1], classes=canonical)
    second_vote = WeightedVote([second], [1], classes=canonical)
    np.testing.assert_array_equal(first_vote.predict(X), ["dog", "ant"])
    np.testing.assert_array_equal(first_vote.predict(X), second_vote.predict(X))
    np.testing.assert_array_equal(first_vote.predict_proba(X), second_vote.predict_proba(X))


def test_weighted_regression_survives_serialization():
    X = np.zeros((3, 1))
    estimators = [FixedEstimator([1, 2, 3]), FixedEstimator([5, 3, -1])]
    vote = WeightedVote(estimators, [3, 1])
    vote = pickle.loads(pickle.dumps(vote))
    np.testing.assert_allclose(vote.predict(X), [2.0, 2.25, 2.0])
    with pytest.raises(AttributeError, match="only for classification"):
        vote.predict_proba(X)


@pytest.mark.parametrize("weights", [[], [0], [-1], [np.nan], [np.inf], [1, 2], [[1]]])
def test_rejects_invalid_weights(weights):
    with pytest.raises(ValueError, match="weight"):
        WeightedVote([FixedEstimator([0])], weights)


@pytest.mark.parametrize(
    ("probabilities", "model_classes", "canonical", "error"),
    [
        ([[1]], ["other"], ["ant"], "absent"),
        ([[0, 1]], ["ant", "ant"], ["ant"], "unique"),
        ([[1]], ["ant"], ["ant", "ant"], "unique"),
        ([[0, 1]], ["ant"], ["ant"], "shape"),
        ([[1], [1]], ["ant"], ["ant"], "shape"),
        ([[0]], ["ant"], ["ant"], "positive row mass"),
        ([[-0.1, 1.1]], ["ant", "bee"], ["ant", "bee"], "nonnegative"),
        ([[np.nan]], ["ant"], ["ant"], "finite"),
    ],
)
def test_rejects_invalid_probability_and_class_inputs(probabilities, model_classes, canonical, error):
    with pytest.raises(ValueError, match=error):
        aligned_proba(FixedEstimator(probabilities, model_classes), [[0]], canonical)


@pytest.mark.parametrize("prediction", [[np.inf], [[1]], [1, 2]])
def test_rejects_invalid_regression_predictions(prediction):
    vote = WeightedVote([FixedEstimator(prediction)], [1])
    with pytest.raises(ValueError, match="finite vector matching the input rows"):
        vote.predict([[0]])
