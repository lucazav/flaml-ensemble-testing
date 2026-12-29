"""Regression tests for the adapter's native search and validation capture."""

from time import perf_counter
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from flaml import AutoML, tune
from sklearn.datasets import make_classification

from flaml_ensemble import CaruanaAutoML
from flaml_ensemble._capture import Fold, ValidationMetric
from flaml_ensemble.automl import _Trial, _TrialSearch


def test_sgd_accuracy_uses_native_predictions_for_trial_search():
    X, y = make_classification(n_samples=120, n_features=6, n_informative=4, n_classes=3, random_state=5)
    # Modified Huber probabilities can tie when decision scores differ.
    options = {
        "metric": "accuracy",
        "estimator_list": ["sgd"],
        "max_iter": 3,
        "eval_method": "holdout",
        "custom_hp": {
            "sgd": {
                "loss": {"domain": tune.choice(["modified_huber"]), "init_value": "modified_huber"},
                "eta0": {"domain": tune.choice([5.0]), "init_value": 5.0},
            }
        },
        "seed": 42,
        "n_jobs": 1,
        "verbose": 0,
        "learner_selector": "roundrobin",
        "allow_label_overlap": False,
        "auto_augment": False,
        "sample": False,
        "mlflow_logging": False,
    }
    control = AutoML()
    control.fit(X, y, **options)
    adapter = CaruanaAutoML().fit(X, y, **options)
    assert adapter.automl_.best_loss == pytest.approx(control.best_loss)
    assert adapter.automl_.best_config == control.best_config
    np.testing.assert_array_equal(adapter.predict(X, strategy="single"), control.predict(X))


@pytest.mark.parametrize("classification", [True, False])
def test_invalid_predictions_discard_trial_and_preserve_fold_positions(classification):
    classes = np.array([0, 1]) if classification else None
    metric = ValidationMetric("log_loss" if classification else "rmse", classes, n_folds=2)
    X = [np.array([[11], [12]]), np.array([[21], [22]])]
    y = [np.array([0, 1]), np.array([1, 0])]
    predictions = np.array([[0.7, 0.3], [0.2, 0.8]]) if classification else np.array([0, 1])
    invalid = np.array([[np.nan, 0.3], [0.2, 0.8]]) if classification else np.array([0])

    def evaluate(fold, values):
        model = Mock(classes_=classes)
        model.predict_proba.return_value = model.predict.return_value = values
        return metric(X[fold], y[fold], model, classes, None, None, None, None, {}, None, None)[0]

    assert np.isfinite(evaluate(0, predictions))
    assert np.isfinite(evaluate(1, predictions))
    expected = np.concatenate([predictions, predictions])
    np.testing.assert_array_equal(metric.finish_trial(True), expected)

    assert np.isposinf(evaluate(0, invalid))
    assert np.isfinite(evaluate(1, predictions))
    assert metric.finish_trial(False) is None

    assert np.isfinite(evaluate(0, predictions))
    assert np.isfinite(evaluate(1, predictions))
    np.testing.assert_array_equal(metric.finish_trial(True), expected)


def test_duplicate_trial_configurations_share_refitted_estimators(monkeypatch):
    search = _TrialSearch()
    search.iterations = 8
    search.max_candidates = 50
    search.started = perf_counter()
    search.data_size_full = 20
    search._state.metric = ValidationMetric("rmse", None, n_folds=1)
    search._state.metric.folds = [Fold(np.array([0]), None, None)]
    standard_refit = object()
    other_refit = object()
    train = Mock(return_value=(other_refit, 0.0))
    monkeypatch.setattr(search._state, "_train_with_config", train)

    def fake_search(self):
        self._best_estimator = "rf"
        self._state.best_loss = 1.0
        self._trained_estimator = standard_refit
        self.pool = [
            _Trial(5, "rf", {"n_estimators": 4}, 1.00, np.array([1.00])),
            _Trial(7, "rf", {"n_estimators": 4}, 1.01, np.array([-1.01])),
            _Trial(9, "rf", {"n_estimators": 8}, 1.02, np.array([1.02])),
            _Trial(13, "rf", {"n_estimators": 8}, 1.03, np.array([-1.03])),
        ]

    monkeypatch.setattr(AutoML, "_search", fake_search)
    search._search()

    assert [member["trial_id"] for member in search.members] == [5, 7, 9, 13]
    assert search.vote.estimators == (standard_refit, standard_refit, other_refit, other_refit)
    train.assert_called_once_with("rf", {"n_estimators": 8}, 20, is_retrain=True)


@pytest.mark.parametrize("eval_method", ["holdout", "cv"])
def test_actual_flaml_folds_are_disjoint_and_capture_list_weights(monkeypatch, eval_method):
    X, y = make_classification(n_samples=90, n_features=6, random_state=500)
    original_labels = np.array([-7, 50])
    row_start = 1000
    rows = np.arange(row_start, row_start + len(y))
    weights = np.linspace(1.0, 2.0, len(y))
    X = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    X["row_id"] = rows
    validation_folds = []
    capture = ValidationMetric.__call__

    def inspect(self, X_val, y_val, estimator, labels, X_train, y_train, weight_val, *args):
        val_rows = X_val["row_id"].to_numpy(dtype=int)
        train_rows = X_train["row_id"].to_numpy(dtype=int)
        assert not set(val_rows).intersection(train_rows)
        assert set(val_rows).union(train_rows) == set(rows)
        np.testing.assert_array_equal(y_val, y[val_rows - row_start])
        np.testing.assert_array_equal(y_train, y[train_rows - row_start])
        np.testing.assert_allclose(weight_val, weights[val_rows - row_start])
        validation_folds.append(tuple(val_rows))
        return capture(self, X_val, y_val, estimator, labels, X_train, y_train, weight_val, *args)

    monkeypatch.setattr(ValidationMetric, "__call__", inspect)
    options = {
        "metric": "roc_auc",
        "eval_method": eval_method,
        "n_splits": 3,
        "max_iter": 3,
        "estimator_list": ["rf"],
        "seed": 42,
        "n_jobs": 1,
        "verbose": 0,
        "learner_selector": "roundrobin",
        "allow_label_overlap": False,
        "auto_augment": False,
        "sample": False,
        "mlflow_logging": False,
    }
    adapter = CaruanaAutoML().fit(X, original_labels[y], sample_weight=weights.tolist(), **options)
    control = AutoML()
    control.fit(X, original_labels[y], sample_weight=weights, **options)

    n_folds = 3 if eval_method == "cv" else 1
    first_trial = validation_folds[:n_folds]
    assert adapter.n_trials_ == 3
    assert validation_folds == first_trial * adapter.n_trials_
    if eval_method == "cv":
        assert sorted(row for fold in first_trial for row in fold) == rows.tolist()
    assert adapter.automl_.best_loss == pytest.approx(control.best_loss)
    np.testing.assert_array_equal(adapter.classes_, original_labels)
    probabilities = adapter.predict_proba(X)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    np.testing.assert_array_equal(adapter.predict(X), original_labels[probabilities.argmax(axis=1)])
    np.testing.assert_array_equal(adapter.predict(X, strategy="single"), control.predict(X))
