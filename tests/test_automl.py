"""Integration checks with the real FLAML search and refit code."""

import json
import pickle
from collections import Counter

import numpy as np
import pandas as pd
import pytest
from flaml import AutoML
from sklearn.datasets import make_classification, make_regression
from sklearn.exceptions import NotFittedError

from flaml_ensemble import CaruanaAutoML
from flaml_ensemble._capture import ValidationMetric


def dataset(n_classes):
    options = {"n_samples": 240, "n_features": 8, "random_state": 42}
    if n_classes:
        X, y = make_classification(**options, n_classes=n_classes, n_informative=6)
        y = np.array(["zebra", "apple", "orange"])[y]
    else:
        X, y = make_regression(**options)
    return X, y


@pytest.mark.parametrize("eval_method", ["holdout", "cv"])
@pytest.mark.parametrize("n_classes,metric", [(2, "roc_auc"), (3, "log_loss"), (0, "rmse")])
def test_native_winner_and_vote(eval_method, n_classes, metric):
    X, y = dataset(n_classes)
    options = {
        "task": "classification" if n_classes else "regression",
        "metric": metric,
        "eval_method": eval_method,
        "estimator_list": ["rf", "extra_tree", "lgbm"],
        "learner_selector": "roundrobin",
        "auto_augment": False,
        "allow_label_overlap": False,
        "sample": False,
        "mlflow_logging": False,
        "max_iter": 6,
        "time_budget": -1,
        "seed": 42,
        "n_splits": 3,
        "verbose": 0,
        "n_jobs": 1,
    }
    native = AutoML()
    native.fit(X[:-30], y[:-30], **options)
    adapter = CaruanaAutoML().fit(X[:-30], y[:-30], **options)
    assert adapter.best_estimator == native.best_estimator
    assert adapter.automl_.best_loss == pytest.approx(native.best_loss)
    assert adapter.automl_.best_config == native.best_config
    test = X[-30:]
    np.testing.assert_array_equal(adapter.predict(test, strategy="single"), native.predict(test))
    assert adapter.n_trials_ == adapter.n_candidates_ == 6
    assert len(adapter.trajectory_) == 6
    assert not adapter.automl_.pool
    assert not hasattr(adapter.automl_._state, "X_train")
    counts = Counter(adapter.trajectory_[: adapter.selection_positions_])
    assert counts == {m["trial_id"]: m["count"] for m in adapter.members_}
    json.dumps(adapter.members_, allow_nan=False)
    assert sum(m["weight"] for m in adapter.members_) == pytest.approx(1.0)
    restored = pickle.loads(pickle.dumps(adapter))
    np.testing.assert_array_equal(restored.predict(test), adapter.predict(test))
    np.testing.assert_array_equal(
        adapter.predict(test, strategy="auto"), adapter.predict(test, strategy=adapter.chosen_strategy_)
    )
    if n_classes:
        probs = adapter.predict_proba(test)
        np.testing.assert_allclose(probs.sum(axis=1), 1)
        np.testing.assert_array_equal(adapter.classes_, np.unique(y))
        np.testing.assert_array_equal(adapter.predict(test), adapter.classes_[probs.argmax(axis=1)])
        np.testing.assert_allclose(adapter.predict_proba(test, strategy="single"), native.predict_proba(test))
    else:
        assert np.isfinite(adapter.predict(test)).all()
        with pytest.raises(ValueError, match="classification"):
            adapter.predict_proba(test)


def test_one_family_cap_refit_and_fresh_fit():
    X, y = dataset(2)
    model = CaruanaAutoML(max_candidates=3, strategy="auto")
    with pytest.raises(NotFittedError):
        model.predict(X)
    model.fit(X, y, max_iter=7, estimator_list=["rf"])
    assert model.n_trials_ == 7
    assert model.n_candidates_ == 3
    assert all(m["learner"] == "rf" for m in model.members_)
    model.fit(X, X[:, 0], task="regression", max_iter=2, estimator_list=["extra_tree"])
    assert model.classes_ is None
    assert model.n_trials_ == model.n_candidates_ == 2
    assert model.best_estimator == "extra_tree"
    with pytest.raises(ValueError, match="strategy"):
        model.predict(X, strategy="stack")


def test_single_candidate_tie_reuses_full_fit():
    X, y = dataset(2)
    data = pd.DataFrame(X, columns=list("abcdefgh"))
    data["group"] = pd.Categorical(np.where(X[:, 0] > 0, "A", "B"))
    data.loc[10:20, "d"] = np.nan
    model = CaruanaAutoML(max_candidates=1, iterations=1).fit(
        data, y, metric="accuracy", estimator_list=["rf", "extra_tree"], max_iter=4
    )
    assert model.vote_score_ == model.single_score_
    assert model.chosen_strategy_ == "single"
    assert model.automl_.vote.estimators[0] is model.automl_.model
    np.testing.assert_array_equal(model.predict(data), model.predict(data, strategy="single"))


@pytest.mark.parametrize(
    "bad",
    [
        {"max_iter": 1},
        {"eval_method": "auto"},
        {"metric": "rmse"},
        {"sample": True},
        {"auto_augment": True},
        {"retrain_full": False},
        {"n_concurrent_trials": 2},
        {"task": "forecast"},
        {"groups": [1, 2]},
        {"split_type": "time"},
        {"ensemble": True},
        {"allow_label_overlap": True},
    ],
)
def test_incompatible_settings(bad):
    with pytest.raises(ValueError):
        CaruanaAutoML().fit(*dataset(2), **bad)


def test_weighted_fold_mean_and_row_order():
    class Dummy:
        def predict(self, X):
            return np.zeros(len(X))

    metric = ValidationMetric("rmse", None, 2)

    def evaluate(X, y, weights):
        return metric(X, y, Dummy(), None, None, None, weights, None, {}, None, None)[0]

    X = pd.DataFrame({"n": [2, 4]})
    assert evaluate(X, [0, 3], [3, 1]) == pytest.approx(1.5)
    assert evaluate(X, [6, 6], [1, 1]) == pytest.approx(6)
    assert metric.score(metric.finish_trial(True)) == pytest.approx(3.75)
    with pytest.raises(RuntimeError, match="rows"):
        evaluate(X.iloc[::-1], [0, 3], [3, 1])


@pytest.mark.parametrize("n_classes", [0, 2, 3])
def test_vote_matches_sklearn_voting_on_the_same_refitted_estimators(n_classes):
    """The Azure prefitted wrappers delegate weighted averages to sklearn."""
    from sklearn.ensemble import VotingClassifier, VotingRegressor

    X, y = dataset(n_classes)
    fitted = CaruanaAutoML().fit(
        X[:-30], y[:-30], task="classification" if n_classes else "regression", max_iter=10
    )
    members = [
        (str(m["trial_id"]), estimator)
        for m, estimator in zip(fitted.members_, fitted.automl_.vote.estimators, strict=True)
    ]
    weights = [m["count"] for m in fitted.members_]
    transformed = fitted.automl_.preprocess(X[-30:])
    if n_classes:
        reference = VotingClassifier(members, voting="soft", weights=weights)
    else:
        reference = VotingRegressor(members, weights=weights)
    reference.estimators_ = [estimator for _, estimator in members]
    if n_classes:
        np.testing.assert_allclose(fitted.predict_proba(X[-30:]), reference.predict_proba(transformed))
    else:
        np.testing.assert_allclose(fitted.predict(X[-30:]), reference.predict(transformed))


@pytest.mark.parametrize("weights", [[1.0], [0.0] * 240, [-0.5] * 240, [np.nan] * 240])
def test_invalid_training_weights(weights):
    with pytest.raises(ValueError, match="sample_weight"):
        CaruanaAutoML().fit(*dataset(2), sample_weight=weights)
