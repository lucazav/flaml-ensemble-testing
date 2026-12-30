from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from flaml import tune
from flaml.automl.model import LGBMEstimator
from sklearn.datasets import make_classification, make_regression

from benchmarks import expanded_portfolio_fit, timed
from flaml_ensemble import automl
from flaml_portfolio._search import matches_start
from flaml_portfolio.portfolio import LEARNERS, Point, load_portfolio

PORTFOLIO = Path(__file__).parents[1] / "benchmarks" / "portfolio" / "cost-six.json"
BUDGET = {"seconds_per_fit": 1e-6, "max_trials": 150, "pilot_seconds": timed.BUDGETS[146818]["pilot_seconds"]}


def _data(kind):
    if kind == "regression":
        return make_regression(n_samples=240, n_features=8, random_state=701)
    return make_classification(
        n_samples=240,
        n_features=8,
        n_informative=6,
        n_classes=3 if kind == "multiclass" else 2,
        random_state=701,
    )


@pytest.mark.parametrize(
    "kind,metric,prefix_size",
    [
        ("binary", "roc_auc", 0),
        ("binary", "roc_auc", 3),
        ("binary", "roc_auc", 6),
        ("multiclass", "log_loss", 3),
        ("multiclass", "log_loss", 6),
        ("regression", "rmse", 3),
        ("regression", "rmse", 6),
    ],
)
def test_native_cfo_tail_and_original_adapter_parity(kind, metric, prefix_size, monkeypatch):
    X, y = _data(kind)
    starts = load_portfolio(PORTFOLIO).starts(kind, prefix_size)
    options = timed.SETTINGS | {
        "task": "regression" if metric == "rmse" else "classification",
        "metric": metric,
        "max_iter": 12,
        "seed": 137,
        "hpo_method": "cfo",
        "custom_hp": {
            learner: {
                "n_estimators": {
                    "domain": tune.lograndint(4, 129),
                    "init_value": 4,
                    "low_cost_init_value": 4,
                }
            }
            for learner in LEARNERS
        },
    }
    if starts:
        options["starting_points"] = deepcopy(starts)
    reference = automl.CaruanaAutoML().fit(X[:200], y[:200], **options)
    if prefix_size == 3:
        assert starts == load_portfolio(PORTFOLIO.with_name("cost-v1.json")).starts(kind, 3)
    options.pop("starting_points", None)
    portfolio = {0: None, 3: "cost-three", 6: "cost-six"}[prefix_size]
    packaged = automl.CaruanaAutoML(portfolio=portfolio).fit(X[:200], y[:200], **options)
    original_search = automl._TrialSearch
    native_run = tune.run
    queued_points = []

    def record_queue(*args, search_alg, **kwargs):
        queued_points.append(len(search_alg.searcher._points_to_evaluate))
        return native_run(*args, search_alg=search_alg, **kwargs)

    monkeypatch.setattr(tune, "run", record_queue)
    model, stats = expanded_portfolio_fit.fit(
        X[:200],
        y[:200],
        metric=metric,
        seed=137,
        starts=starts,
        budget=BUDGET | {"seconds_per_fit": 30, "max_trials": 12},
        history=[],
    )

    assert automl._TrialSearch is original_search
    assert type(model) is automl.CaruanaAutoML
    assert stats["strategy"] == "vote"
    assert stats["trials"] == stats["candidates"] == 12
    assert stats["portfolio_trials"] == prefix_size
    assert stats["cfo_trials"] == 12 - prefix_size
    # CFO initializes its own first point for each learner when no starts are supplied.
    cycles = max(1, prefix_size // len(LEARNERS))
    queue_sizes = [remaining for remaining in range(cycles, 0, -1) for _ in LEARNERS]
    assert queued_points == queue_sizes + [0] * (12 - len(queue_sizes))
    assert stats["trajectory"] == reference.trajectory_
    assert stats["positions"] == reference.selection_positions_
    assert model.members_ == reference.members_
    assert stats["validation_single"] == reference.single_score_
    assert stats["validation_vote"] == reference.vote_score_
    assert packaged.n_trials_ == 12 and packaged.n_starts_ == prefix_size
    for event, expected in zip(packaged.start_trials_, stats["starts"]["events"], strict=True):
        assert event == {key: expected[key] for key in event}
    assert packaged.members_ == reference.members_
    assert packaged.trajectory_ == reference.trajectory_
    assert packaged.single_score_ == reference.single_score_
    assert packaged.vote_score_ == reference.vote_score_
    predict = "predict" if metric == "rmse" else "predict_proba"
    for strategy in ("vote", "single", "auto"):
        np.testing.assert_array_equal(
            getattr(packaged, predict)(X[200:], strategy=strategy),
            getattr(reference, predict)(X[200:], strategy=strategy),
        )
        np.testing.assert_array_equal(
            getattr(model, predict)(X[200:], strategy=strategy),
            getattr(reference, predict)(X[200:], strategy=strategy),
        )


@pytest.mark.parametrize("prefix_size", [0, 3, 6])
def test_common_minimum_and_startup_audit(prefix_size, monkeypatch):
    X, y = _data("binary")
    starts = load_portfolio(PORTFOLIO).starts("binary", prefix_size)
    seen = []

    def reserve(method, pilot, recent, n_trials, cost):
        seen.append((method, recent, n_trials, cost))
        return 2.0

    monkeypatch.setattr(timed, "reserve", reserve)
    timing = {"candidates": 3, "post_seconds": 0.012, "selection_seconds": 0.002}
    history = [timing | {"seconds": 0.12, "score": 500}, {"seconds": 0.01, "score": -1000}]
    model, stats = expanded_portfolio_fit.fit(
        X, y, metric="roc_auc", seed=42, starts=starts, budget=BUDGET, history=history
    )

    assert seen == [("vote", [timing], 6, 0.0)]
    assert stats["target_seconds"] == timed.allowance(BUDGET["seconds_per_fit"], history)
    assert stats["trials"] == stats["candidates"] == 6
    assert stats["portfolio_trials"] == prefix_size
    assert stats["cfo_trials"] == 6 - prefix_size
    assert len(stats["trajectory"]) == 15
    assert stats["seconds"] == pytest.approx(stats["search_seconds"] + stats["post_seconds"])
    assert stats["seconds"] > stats["target_seconds"]
    assert stats["native_refit_seconds"] > 0
    assert (
        stats["native_refit_seconds"] + stats["selection_seconds"] + stats["extra_refit_seconds"]
        <= stats["post_seconds"]
    )
    prefix = stats["starts"]
    assert prefix["planned"] == prefix["dispatched"] == prefix["accepted"] == prefix_size
    assert prefix["skipped"] == 0
    assert prefix["skipped_ids"] == []
    events = prefix["events"]
    assert [event["trial_id"] for event in events] == list(range(prefix_size))
    assert [event["learner"] for event in events] == list(LEARNERS) * (prefix_size // 3)
    assert [event["queue_position"] for event in events] == [trial // 3 for trial in range(prefix_size)]
    for event in events:
        learner, position = event["learner"], event["queue_position"]
        assert event["valid"] and event["seconds"] > 0
        assert event["requested"] == starts[learner][position]
        assert matches_start(event["requested"], event["dispatched"])
        for stage in ("requested", "dispatched", "effective"):
            assert event[f"{stage}_id"] == Point.from_dict(learner, event[stage]).id
    assert sum(event["seconds"] for event in events) <= stats["search_seconds"]
    assert np.isfinite(model.predict(X)).all()


def test_effective_duplicates_from_tree_count_changes_are_retained(monkeypatch):
    X, y = _data("binary")
    starts = load_portfolio(PORTFOLIO).starts("binary", 6)
    base = starts["lgbm"][0] | {"n_estimators": 12}
    starts["lgbm"] = [base, base | {"n_estimators": 16}]
    native_fit = LGBMEstimator.fit

    def limit_tree_count(estimator, *args, **kwargs):
        # Exercise SearchState.update when the learner uses fewer trees than requested.
        estimator.params["n_estimators"] = 4
        return native_fit(estimator, *args, **kwargs)

    monkeypatch.setattr(LGBMEstimator, "fit", limit_tree_count)
    _, stats = expanded_portfolio_fit.fit(
        X, y, metric="roc_auc", seed=42, starts=starts, budget=BUDGET, history=[]
    )

    first, second = [event for event in stats["starts"]["events"] if event["learner"] == "lgbm"]
    assert first["requested_id"] != second["requested_id"]
    assert first["effective_id"] == second["effective_id"]
    assert first["valid"] and second["valid"]
    assert stats["candidates"] == 6


def test_invalid_second_starts_and_changed_dispatch_raise(monkeypatch):
    X, y = _data("binary")
    starts = load_portfolio(PORTFOLIO).starts("binary", 6)
    options = {"metric": "roc_auc", "seed": 42, "budget": BUDGET, "history": []}
    original_search = automl._TrialSearch
    with pytest.raises(ValueError, match="min_trials = 6"):
        expanded_portfolio_fit.fit(X, y, starts={}, **(options | {"budget": BUDGET | {"min_trials": 3}}))
    uneven = deepcopy(starts)
    uneven["rf"].pop()
    with pytest.raises(ValueError, match="one or two points per tree family"):
        expanded_portfolio_fit.fit(X, y, starts=uneven, **options)
    invalid = deepcopy(starts)
    invalid["rf"][1]["n_estimators"] = 130
    with pytest.raises(ValueError, match="Invalid or filtered starting point for rf"):
        expanded_portfolio_fit.fit(X, y, starts=invalid, **options)
    repeated = deepcopy(starts)
    repeated["rf"][1] = repeated["rf"][0].copy()
    with pytest.raises(ValueError, match="Expected distinct starting points for rf"):
        expanded_portfolio_fit.fit(X, y, starts=repeated, **options)
    assert automl._TrialSearch is original_search

    native_run = tune.run
    calls = 0

    def change_dispatch(*args, **kwargs):
        nonlocal calls
        analysis = native_run(*args, **kwargs)
        calls += 1
        if calls == 4:
            analysis.trials[-1].last_result["config"]["n_estimators"] = 26
        return analysis

    monkeypatch.setattr(tune, "run", change_dispatch)
    with pytest.raises(RuntimeError, match="Unexpected FLAML dispatch at portfolio trial 3 for rf"):
        expanded_portfolio_fit.fit(X, y, starts=starts, **options)
    assert automl._TrialSearch is original_search
