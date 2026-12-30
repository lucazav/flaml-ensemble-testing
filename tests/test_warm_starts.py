"""Exercise the two packaged portfolios without any benchmark files."""

import json
import pickle

import numpy as np
import pytest
from flaml import AutoML, tune
from flaml.automl.model import LGBMEstimator
from sklearn.datasets import make_classification, make_regression

from flaml_ensemble import CaruanaAutoML


def data(kind="binary", rows=220):
    if kind == "regression":
        return make_regression(n_samples=rows, n_features=7, random_state=7)
    X, y = make_classification(
        n_samples=rows, n_features=7, n_informative=5, n_classes=2 if kind == "binary" else 3, random_state=7
    )
    return X, np.array(["c", "a", "b"])[y]


@pytest.mark.parametrize("kind", ["binary", "multiclass", "regression"])
@pytest.mark.parametrize("name,size", [("cost-three", 3), ("cost-six", 6)])
def test_exact_budget_and_cv(kind, name, size):
    X, y = data(kind)
    model = CaruanaAutoML(strategy="auto", portfolio=name, max_candidates=2)
    model.fit(X, y, task=kind, eval_method="cv", n_splits=3, max_iter=size)
    assert model.portfolio == name
    assert model.n_trials_ == model.n_starts_ == size
    assert model.n_candidates_ == 2
    assert model.automl_._hpo_method == "cfo"
    assert [r["trial_id"] for r in model.start_trials_] == list(range(size))
    assert [r["learner"] for r in model.start_trials_] == ["rf", "extra_tree", "lgbm"] * (size // 3)
    assert sum(m["weight"] for m in model.members_) == pytest.approx(1.0)
    json.dumps(model.start_trials_, allow_nan=False)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(X), model.predict(X, strategy=model.chosen_strategy_))
    if kind != "regression":
        np.testing.assert_allclose(restored.predict_proba(X).sum(axis=1), 1)


def test_none_preserves_existing_cfo_and_manual_starting_points():
    X, y = data()
    reference = CaruanaAutoML().fit(X, y, max_iter=8)
    model = CaruanaAutoML(portfolio=None).fit(X, y, max_iter=8)
    assert reference.portfolio is None and model.n_starts_ == 0 and model.start_trials_ == []
    assert model.automl_._hpo_method == "cfo"
    assert reference.members_ == model.members_
    np.testing.assert_array_equal(reference.predict_proba(X), model.predict_proba(X))
    manual = {"rf": [{"n_estimators": 8, "max_leaves": 16, "max_features": 0.75, "criterion": "gini"}]}
    model.fit(X, y, max_iter=3, estimator_list=["rf"], starting_points=manual)
    assert model.n_starts_ == 0
    assert model.automl_._search_states["rf"].init_config == manual["rf"]


@pytest.mark.parametrize(
    "portfolio,options,message",
    [
        ("three", {}, "portfolio"),
        (True, {}, "portfolio"),
        ("cost-three", {"max_iter": 2}, "max_iter"),
        ("cost-six", {"max_iter": 5}, "max_iter"),
        ("cost-six", {"starting_points": {"rf": []}}, "starting_points"),
        ("cost-three", {"estimator_list": ["rf"]}, "estimator_list"),
        ("cost-three", {"estimator_list": ["lgbm", "rf", "extra_tree"]}, "estimator_list"),
        ("cost-six", {"hpo_method": "random"}, "hpo_method"),
        ("cost-six", {"learner_selector": "sample"}, "learner_selector"),
    ],
)
def test_incompatible_options_are_reported(portfolio, options, message):
    with pytest.raises(ValueError, match=message):
        CaruanaAutoML(portfolio=portfolio).fit(*data(), **options)


@pytest.mark.parametrize("max_iter", [6, 12])
def test_incompatible_space_is_reported_before_any_fit(max_iter, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("No trial should run with an incompatible portfolio")

    monkeypatch.setattr(tune, "run", unexpected)
    with pytest.raises(ValueError, match="rf.*max_leaves.*portfolio=None"):
        CaruanaAutoML(portfolio="cost-six").fit(*data(rows=60), max_iter=max_iter)
    custom = {"lgbm": {"n_estimators": {"domain": tune.randint(4, 9), "init_value": 4}}}
    with pytest.raises(ValueError, match="lgbm.*n_estimators"):
        CaruanaAutoML(portfolio="cost-six").fit(*data(), max_iter=max_iter, custom_hp=custom)


def test_requested_and_effective_params_survive_refitting(monkeypatch):
    X, y = data()
    original = LGBMEstimator.fit

    def limit_trees(learner, *args, **kwargs):
        learner.params["n_estimators"] = 4
        return original(learner, *args, **kwargs)

    monkeypatch.setattr(LGBMEstimator, "fit", limit_trees)
    model = CaruanaAutoML(portfolio="cost-six").fit(X, y, max_iter=8)
    event = model.start_trials_[2]
    assert event["requested"]["n_estimators"] == event["dispatched"]["n_estimators"] == 12
    assert event["effective"]["n_estimators"] == 4
    event["requested"]["n_estimators"] = 37
    model.fit(X, y, max_iter=6)
    assert model.start_trials_[2]["requested"]["n_estimators"] == 12
    model.portfolio = None
    model.fit(X, y, max_iter=2)
    assert not model.start_trials_ and model.n_starts_ == 0


def test_search_can_stop_before_every_start(monkeypatch):
    # Simulate a stop at a trial boundary without a machine-dependent time limit.
    monkeypatch.setattr(AutoML, "_select_estimator", lambda self, active: None)
    X, y = data()
    with pytest.warns(UserWarning, match="1 of 6 portfolio starts"):
        model = CaruanaAutoML(portfolio="cost-six").fit(X, y, max_iter=10)
    assert model.n_trials_ == model.n_starts_ == 1
    assert model.start_trials_[0]["learner"] == "rf"
    np.testing.assert_array_equal(model.predict(X), model.predict(X, strategy="single"))


def test_changed_second_cycle_is_detected(monkeypatch):
    original = tune.run
    calls = 0

    def change_dispatch(*args, **kwargs):
        nonlocal calls
        result = original(*args, **kwargs)
        calls += 1
        if calls == 4:
            result.trials[-1].last_result["config"]["n_estimators"] = 10
        return result

    monkeypatch.setattr(tune, "run", change_dispatch)
    with pytest.raises(RuntimeError, match="trial 3"):
        CaruanaAutoML(portfolio="cost-six").fit(*data(), max_iter=8)
