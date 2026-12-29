"""An estimator using native FLAML trials and held-out selection."""

import json
import pickle
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.exceptions import NotFittedError

from flaml_ensemble._capture import Fold, ValidationMetric
from flaml_portfolio import PortfolioAutoML
from flaml_portfolio._search import Budget, Candidate, PortfolioSearch, should_stop
from flaml_portfolio.portfolio import Point, Portfolio


@pytest.fixture
def portfolio():
    def points(kind):
        params = {"n_estimators": 6, "max_features": 0.6, "max_leaves": 8}
        if kind != "regression":
            params["criterion"] = "gini"
        return (
            Point.from_dict("rf", params),
            Point.from_dict("extra_tree", params),
            Point.from_dict(
                "lgbm",
                {
                    "n_estimators": 6,
                    "num_leaves": 8,
                    "min_child_samples": 8,
                    "learning_rate": 0.1,
                    "log_max_bin": 8,
                    "colsample_bytree": 1.0,
                    "reg_alpha": 0.0009765625,
                    "reg_lambda": 1.0,
                },
            ),
        )

    return Portfolio.build(
        by_kind={k: points(k) for k in ("regression", "binary", "multiclass")},
        source_manifest_sha256="1" * 64,
        grid_sha256="2" * 64,
        builder_revision="3" * 40,
        seed=701,
    )


@pytest.mark.parametrize("eval_method", ["holdout", "cv"])
@pytest.mark.parametrize("classes,metric", [(2, "roc_auc"), (3, "log_loss"), (0, "rmse")])
def test_predictor_end_to_end(portfolio, classes, metric, eval_method):
    kw = {"n_samples": 210, "n_features": 7, "random_state": 83}
    X, y = (
        make_classification(**kw, n_classes=classes, n_informative=6, n_redundant=0)
        if classes
        else make_regression(**kw)
    )
    X = pd.DataFrame(X, columns=list("abcdefg"))
    X.loc[::13, "a"] = np.nan
    X["letter"] = pd.Categorical(np.where(X.b > 0, "A", "B"))
    if classes:
        y = np.array(["zebra", "apple", "orange"])[y]
    est = PortfolioAutoML(portfolio=portfolio)
    with pytest.raises(NotFittedError):
        est.predict(X)
    task = "classification" if classes else "regression"
    est.fit(
        X[:180],
        y[:180],
        task=task,
        max_iter=6,
        eval_method=eval_method,
        sample_weight=np.linspace(0.5, 2.0, 180),
    )
    assert est.metric_ == metric and est.n_trials_ == 6 and len(est.trial_log_) == 6
    assert 1 <= len(est.members_) <= 3
    assert sum(m["weight"] for m in est.members_) == pytest.approx(1.0)
    assert all(t >= 0 for t in est.timings_.values())
    assert est.n_starts_ == 3 and est.automl_.pool == []
    assert not hasattr(est.automl_._state, "X_train")
    assert not hasattr(est.automl_._state, "weight_val")
    assert not hasattr(est.automl_._state, "sample_weight_all")
    json.dumps([est.members_, est.trial_log_], allow_nan=False)
    before = pickle.loads(pickle.dumps(est))
    test = X[180:]
    assert np.array_equal(before.predict(test), est.predict(test))
    if classes:
        np.testing.assert_array_equal(est.classes_, np.unique(y))
        probs = est.predict_proba(test)
        np.testing.assert_allclose(probs.sum(axis=1), 1)
        np.testing.assert_array_equal(est.predict(test), est.classes_[probs.argmax(axis=1)])
        if est.chosen_strategy_ == "vote":
            z = est.automl_.preprocess(test)
            manual = sum(
                m["weight"] * p.predict_proba(z) for m, p in zip(est.members_, est.automl_.vote.estimators)
            )
            np.testing.assert_allclose(probs, manual)
    else:
        with pytest.raises(ValueError, match="classification"):
            est.predict_proba(test)
        assert np.isfinite(est.predict(test)).all()
    est.fit(X[:180], np.arange(180.0), task="regression", max_iter=3)
    assert est.metric_ == "rmse" and est.classes_ is None
    with pytest.raises(ValueError, match="metric"):
        est.fit(X[:180], y[:180], task=task, metric="accuracy")
    with pytest.raises(NotFittedError):
        est.predict(test)


def test_failure_and_budget(portfolio, monkeypatch):
    assert not should_stop(10.0, 1, 2, 1.0, 2.0)
    assert should_stop(8.0, 4, 2, 10.0, 1.0)
    assert not should_stop(7.0, 4, 2, 10.0, 1.0)
    X, y = make_regression(n_samples=150, n_features=6, random_state=33)
    model = PortfolioAutoML(portfolio=portfolio)
    model.fit(X, y, task="regression", time_budget=1e-8)
    assert model.n_trials_ == model.n_starts_ == 2
    assert model.skipped_starts_ == [portfolio.by_kind["regression"][-1].id]
    assert model.timings_["overrun_seconds"] > 0
    assert model.automl_.stopped_for_time
    model = PortfolioAutoML(portfolio=portfolio, max_members=1)
    model.fit(X, y, task="regression", max_iter=4)
    assert model.chosen_strategy_ == "single"
    assert model.fallback_reason_ == "no_validation_gain"
    np.testing.assert_array_equal(model.predict(X), model.automl_.predict(X))
    with pytest.raises(ValueError, match="finite"):
        model.fit(X, np.full(len(y), np.inf), task="regression")
    with pytest.raises(ValueError, match="class"):
        model.fit(X, np.zeros(len(y)), task="classification")
    with pytest.raises(TypeError):
        model.fit(X, y, task="regression", starting_points={})
    with pytest.raises(ValueError, match="weight"):
        model.fit(X, y, task="regression", sample_weight=np.zeros(len(y)))
    monkeypatch.setattr(
        PortfolioSearch, "_search_sequential", lambda self: setattr(self, "search_seconds", 0.1)
    )
    with pytest.raises(RuntimeError, match="winner"):
        PortfolioAutoML(portfolio=portfolio, prefix_size=0).fit(X, y, task="regression", max_iter=3)


def test_refit_once_and_recover(portfolio):
    metric = ValidationMetric("rmse", None, 1)
    metric.folds = [Fold(np.ones(2), None, None)]
    initial = Mock()
    extra = Mock()
    train = Mock(return_value=(extra, 0.1))
    fake = SimpleNamespace(
        model=initial,
        best_loss=1.0,
        data_size_full=12,
        _state=SimpleNamespace(metric=metric, _train_with_config=train),
        pool=[Candidate(4, "rf", {}, 1.0, np.zeros(2)), Candidate(9, "extra_tree", {}, 2.0, np.full(2, 3.0))],
    )
    estimator = PortfolioAutoML(portfolio=portfolio, iterations=4)
    estimator._finalize(fake)
    assert fake.vote.estimators == (initial, extra)
    train.assert_called_once_with("extra_tree", {}, 12, is_retrain=True)
    assert estimator.trajectory_ == [4, 9, 4, 4] and estimator.selection_positions_ == 3
    assert [m["count"] for m in estimator.members_] == [2, 1]
    train.side_effect = MemoryError("synthetic")
    estimator._finalize(fake)
    assert fake.vote is None
    assert estimator.chosen_strategy_ == "single"
    assert estimator.fallback_reason_ == "refit_failed:MemoryError"
    assert len(estimator.members_) == 1 and estimator.members_[0]["weight"] == 1
    train.side_effect = AssertionError("unexpected")
    with pytest.raises(AssertionError, match="unexpected"):
        estimator._finalize(fake)


def test_fake_clock_accounts_for_refits(portfolio, monkeypatch):
    # The estimator and its search share a clock. Do not patch FLAML's own clock.
    clock = Mock(side_effect=[0.0, 2.0, 3.0, 5.0, 6.0, 7.0, 8.0])
    monkeypatch.setattr("flaml_portfolio.automl.perf_counter", clock)
    monkeypatch.setattr("flaml_portfolio._search.perf_counter", clock)
    reserve = Mock(return_value=4.0)
    X, y = make_regression(n_samples=150, n_features=6, random_state=33)
    model = PortfolioAutoML(portfolio=portfolio, max_members=1)
    model.fit(X, y, task="regression", _budget=Budget(6.0, 2, reserve))
    reserve.assert_called_once_with(2)
    assert model.timings_ == {
        "total_seconds": 8.0,
        "search_seconds": 3.0,
        "native_refit_seconds": 2.0,
        "selection_seconds": 1.0,
        "extra_refit_seconds": 0.0,
        "overrun_seconds": 2.0,
    }


@pytest.mark.parametrize(
    "init,options,match",
    [
        ({"prefix_size": 1}, {}, "prefix_size"),
        ({}, {"max_iter": 2}, "prefix_size"),
        ({"iterations": 0}, {}, "iterations"),
        ({"max_members": False}, {}, "max_members"),
        ({"max_members": 4, "max_candidates": 3}, {}, "max_members"),
        ({"max_candidates": 0}, {}, "max_candidates"),
        ({}, {"max_iter": 1}, "max_iter"),
        ({}, {"time_budget": float("nan")}, "time_budget"),
        ({}, {"time_budget": 1, "_budget": Budget(1)}, "time_budget"),
        ({}, {"eval_method": "cv", "n_splits": 4}, "class"),
        ({}, {"task": "multiclass"}, "class"),
        ({}, {"sample_weight": np.ones(17)}, "weight"),
    ],
)
def test_invalid_arguments(portfolio, init, options, match):
    with pytest.raises(ValueError, match=match):
        PortfolioAutoML(portfolio=portfolio, **init).fit(
            np.ones((100, 5)), np.arange(100) < 3, **({"task": "classification"} | options)
        )


def test_shuffled_class_columns_without_refitting(portfolio):
    from flaml_ensemble.voting import WeightedVote

    raw = np.ones((1, 2))
    estimator = Mock(classes_=np.array([2, 0, 1]))
    estimator.predict_proba.return_value = np.array([[0.7, 0.2, 0.1]])
    model = PortfolioAutoML(portfolio=portfolio)
    model.classes_ = np.array(["apple", "orange", "zebra"])
    model.automl_ = Mock(vote=WeightedVote([estimator], [1], classes=np.arange(3)))
    model.automl_.preprocess.return_value = raw
    model.automl_.label_transformer.inverse_transform.side_effect = lambda y: model.classes_[y]
    np.testing.assert_array_equal(model.predict(raw), ["zebra"])
    np.testing.assert_allclose(model.predict_proba(raw), [[0.2, 0.1, 0.7]])
    assert model.automl_.preprocess.call_count == 2
    estimator.fit.assert_not_called()
    model.automl_.fit.assert_not_called()
