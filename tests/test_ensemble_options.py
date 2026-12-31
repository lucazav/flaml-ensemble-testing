"""Public opt-in pipeline tests against the actual FLAML training path."""

import json
import pickle
from dataclasses import replace

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression

from flaml_ensemble import CaruanaAutoML, CostPolicy, EnsembleOptions, estimate_selection_bias


def data(metric):
    if metric == "rmse":
        return make_regression(n_samples=260, n_features=8, noise=0.1, random_state=11)
    classes = 2 if metric == "roc_auc" else 3
    x, y = make_classification(
        n_samples=260, n_features=8, n_informative=6, n_classes=classes, random_state=11
    )
    return x, np.array(["blue", "green", "red"])[y]


def train(metric, options=None, *, method="holdout", portfolio="cost-three", max_iter=12):
    x, y = data(metric)
    model = CaruanaAutoML(options=options, portfolio=portfolio)
    model.fit(
        x,
        y,
        task="regression" if metric == "rmse" else "classification",
        metric=metric,
        eval_method=method,
        n_splits=3,
        max_iter=max_iter,
    )
    json.dumps(model.diagnostics_, allow_nan=False)
    assert model.n_trials_ == max_iter
    assert model.n_starts_ == {None: 0, "cost-three": 3, "cost-six": 6}[portfolio]
    assert sum(m["weight"] for m in model.members_) == pytest.approx(1.0)
    assert not model.automl_.pool
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(x), model.predict(x))
    if metric != "rmse":
        p = model.predict_proba(x)
        np.testing.assert_allclose(p.sum(axis=1), 1)
        np.testing.assert_array_equal(model.classes_[p.argmax(axis=1)], model.predict(x))
    return model


@pytest.mark.parametrize("method", ["holdout", "cv"])
@pytest.mark.parametrize("metric", ["roc_auc", "log_loss", "rmse"])
def test_reference_and_fast_use_the_same_members(metric, method):
    reference = train(metric, method=method)
    fast = train(metric, EnsembleOptions(accelerated=True), method=method)
    assert reference.members_ == fast.members_
    assert reference.trajectory_ == fast.trajectory_
    assert reference.vote_score_ == fast.vote_score_
    assert reference.single_score_ == fast.single_score_
    x, _ = data(metric)
    np.testing.assert_array_equal(reference.predict(x), fast.predict(x))
    if metric != "rmse":
        np.testing.assert_array_equal(reference.predict_proba(x), fast.predict_proba(x))


@pytest.mark.parametrize("metric", ["roc_auc", "log_loss", "rmse"])
def test_end_to_end_guidance_with_correction_and_resampling(metric):
    options = EnsembleOptions(
        accelerated=True,
        search_objective="diversity",
        refresh_interval=3,
        corrective=True,
        bootstrap_repeats=3,
    )
    model = train(metric, options, method="cv", max_iter=15)
    diag = model.diagnostics_
    assert diag["search"]["actual_directed_trials"] == 6
    assert diag["search"]["reference_epochs"] == 2
    assert len(diag["guidance"]) == 15
    assert diag["bootstrap"]["valid_repeats"] == 3
    assert diag["bootstrap"]["score"] == pytest.approx(model.vote_score_)
    assert diag["bootstrap"]["scored_oob_coverage"] > 0
    assert min(r["standalone_loss"] for r in diag["guidance"]) == pytest.approx(model.automl_.best_loss)
    if metric == "roc_auc":
        assert diag["corrective"]["applied"] is False
    else:
        assert len(diag["corrective"]["trace"]) >= 1


@pytest.mark.parametrize(
    "params",
    [
        {"search_objective": "test"},
        {"diversity_weight": -1},
        {"ensemble_fraction": 1.0},
        {"refresh_interval": 0},
        {"bootstrap_repeats": -4},
        {"accelerated": 1},
        {"conditional": True, "early_exit": True},
        {"conditional": True, "cost_policy": CostPolicy()},
        {"conditional_penalty": float("inf")},
        {"cost_policy": "latency"},
    ],
)
def test_bad_options_fail_before_fitting(params):
    with pytest.raises(ValueError):
        EnsembleOptions(**params)


@pytest.mark.parametrize(
    "params",
    [
        {"max_bytes": 0},
        {"score_tolerance": -1},
        {"max_latency_ms": float("nan")},
        {"max_refit_seconds": -1},
    ],
)
def test_cost_limits_are_checked(params):
    with pytest.raises(ValueError):
        CostPolicy(**params)


def test_comparison_diagnostic_reorders_all_methods_together():
    rng = np.random.default_rng(42)
    y = np.array(["one", "two"] * 60)
    p = rng.dirichlet([1, 1], size=len(y))
    labels = np.array([1, 1, 2, 2] * 30)
    call = {
        "single": p,
        "vote": p[:, ::-1],
        "stack": p,
        "classes": ["two", "one"],
        "metric": "roc_auc",
        "fold_ids": labels,
    }
    diag = estimate_selection_bias(y, **call)
    assert sum(diag["selection_counts"].values()) == 20
    assert diag["valid_oob_repeats"] == 20
    assert diag["optimism"] == pytest.approx(-diag["oob_minus_apparent"])
    assert diag["apparent_scores"]["vote"] == pytest.approx(1 - diag["apparent_scores"]["stack"])
    json.dumps(diag, allow_nan=False)
    with pytest.raises(ValueError, match="sum to one"):
        estimate_selection_bias(y, **(call | {"stack": p * 2}))
    with pytest.raises(ValueError, match="Unknown class"):
        estimate_selection_bias(y, **(call | {"classes": ["a", "b"]}))


def test_fit_twice_does_not_keep_bootstrap_diagnostics():
    options = EnsembleOptions(accelerated=True, bootstrap_repeats=3)
    model = train("roc_auc", options)
    assert "bootstrap" in model.diagnostics_
    model.options = replace(options, bootstrap_repeats=0)
    model.fit(*data("rmse"), task="regression", metric="rmse", max_iter=5)
    assert "bootstrap" not in model.diagnostics_
    assert model.classes_ is None


@pytest.mark.parametrize("metric", ["rmse", "roc_auc", "log_loss"])
def test_conditional_weights_available_for_new_rows_or_static_fallback(metric):
    model = train(metric, EnsembleOptions(conditional=True, accelerated=True), method="cv")
    x, _ = data(metric)
    weights = model.predict_weights(x[:9])
    assert weights.shape == (9, len(model.members_))
    assert np.all(weights >= 0)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(weights, restored.predict_weights(x[:9]))
    decision = model.diagnostics_["conditional"]
    if decision["applied"]:
        assert model.vote_score_ == pytest.approx(decision["fitted_score"])
    else:
        assert decision["reason"]
        np.testing.assert_allclose(weights[0], [m["weight"] for m in model.members_])


def test_costed_directed_vote_and_label_exit_are_compatible():
    opts = EnsembleOptions(
        accelerated=True,
        search_objective="ensemble",
        corrective=True,
        bootstrap_repeats=3,
        cost_policy=CostPolicy(max_bytes=50_000_000),
        early_exit=True,
    )
    model = train("log_loss", opts, max_iter=15)
    chosen = model.diagnostics_["cost"]["chosen"]
    assert chosen["bytes"] <= opts.cost_policy.max_bytes
    assert model.vote_score_ == pytest.approx(chosen["score"])
    assert chosen["weights"] == pytest.approx([m["weight"] for m in model.members_])
    assert model.last_early_exit_["possible_rows"] == 260 * len(model.members_)
    assert model.last_early_exit_["skipped_rows"] >= 0


def test_impossible_budget_raises_with_frontier():
    from flaml_ensemble import CostInfeasibleError

    with pytest.raises(CostInfeasibleError) as error:
        train("rmse", EnsembleOptions(cost_policy=CostPolicy(max_bytes=1)), max_iter=4)
    assert error.value.diagnostics["chosen"] is None
    assert error.value.diagnostics["frontier"]


@pytest.mark.parametrize("metric, weighted", [("r2", False), ("rmse", True)])
def test_fast_path_accounts_for_reference_fallbacks(metric, weighted):
    x, y = data("rmse")
    more = {"sample_weight": np.ones(len(y))} if weighted else {}
    model = CaruanaAutoML(options=EnsembleOptions(accelerated=True))
    model.fit(x, y, metric=metric, task="regression", max_iter=5, **more)
    assert model.diagnostics_["selector"] == "reference"
    assert model.diagnostics_["selector_fallback_reason"]
    assert model.last_early_exit_ is None


def test_holdout_reference_excludes_validation_features_and_releases_weights(monkeypatch):
    from flaml_ensemble import _conditional

    sizes = []
    fit_gate = _conditional.fit_gate

    def capture(predictions, metric, weights, validation_frames, training_x, **kwargs):
        sizes.append((len(training_x), len(validation_frames[0])))
        return fit_gate(predictions, metric, weights, validation_frames, training_x, **kwargs)

    monkeypatch.setattr(_conditional, "fit_gate", capture)
    x, y = data("rmse")
    model = CaruanaAutoML(options=EnsembleOptions(conditional=True))
    model.fit(
        x, y, metric="rmse", task="regression", max_iter=5, sample_weight=np.ones(len(y)), split_ratio=0.2
    )
    assert sizes == [(208, 52)]
    for key in ("weight_val", "sample_weight_all"):
        assert getattr(model.automl_._state, key, None) is None
    assert np.isfinite(model.predict(x[:3])).all()
