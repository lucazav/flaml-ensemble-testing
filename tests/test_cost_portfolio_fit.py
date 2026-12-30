from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from flaml import tune
from sklearn.datasets import make_classification, make_regression

from benchmarks import cost_portfolio_fit, timed
from flaml_ensemble import automl
from flaml_portfolio.portfolio import LEARNERS, Point, load_portfolio

PORTFOLIO = Path(__file__).parents[1] / "benchmarks" / "portfolio" / "v1.json"
BUDGET = {"seconds_per_fit": 1e-6, "max_trials": 150, "pilot_seconds": timed.BUDGETS[146818]["pilot_seconds"]}


@pytest.mark.parametrize("warm", [False, True])
def test_original_adapter_parity(warm):
    X, y = make_classification(n_samples=240, n_features=8, random_state=701)
    starts = load_portfolio(PORTFOLIO).starts("binary", 3) if warm else {}
    options = timed.SETTINGS | {
        "metric": "roc_auc",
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
    if warm:
        options["starting_points"] = deepcopy(starts)
    reference = automl.CaruanaAutoML().fit(X[:200], y[:200], **options)
    original_search = automl._TrialSearch
    model, stats = cost_portfolio_fit.fit(
        X[:200],
        y[:200],
        metric="roc_auc",
        seed=137,
        starts=starts,
        budget=BUDGET | {"seconds_per_fit": 30, "max_trials": 12},
        history=[],
    )

    assert automl._TrialSearch is original_search
    assert type(model) is automl.CaruanaAutoML
    assert stats["strategy"] == "vote"
    assert stats["trials"] == stats["candidates"] == 12
    assert stats["portfolio_trials"] == (3 if warm else 0)
    assert stats["cfo_trials"] + stats["portfolio_trials"] == stats["trials"]
    assert stats["trajectory"] == reference.trajectory_
    assert len(stats["trajectory"]) == 12
    assert stats["positions"] == reference.selection_positions_
    assert model.members_ == reference.members_
    assert stats["validation_single"] == reference.single_score_
    assert stats["validation_vote"] == reference.vote_score_
    for strategy in ("vote", "single", "auto"):
        np.testing.assert_array_equal(
            model.predict_proba(X[200:], strategy=strategy),
            reference.predict_proba(X[200:], strategy=strategy),
        )
    np.testing.assert_array_equal(
        model.predict_proba(X[200:]), reference.predict_proba(X[200:], strategy="vote")
    )


@pytest.mark.parametrize(
    "kind,metric", [("binary", "roc_auc"), ("multiclass", "log_loss"), ("regression", "rmse")]
)
def test_complete_prefix_and_timing_phases(kind, metric):
    if kind == "regression":
        X, y = make_regression(n_samples=240, n_features=8, random_state=701)
    else:
        X, y = make_classification(
            n_samples=240,
            n_features=8,
            n_informative=6,
            n_classes=3 if kind == "multiclass" else 2,
            random_state=701,
        )
    starts = load_portfolio(PORTFOLIO).starts(kind, 3)
    model, stats = cost_portfolio_fit.fit(
        X, y, metric=metric, seed=42, starts=starts, budget=BUDGET, history=[]
    )

    assert stats["trials"] == stats["candidates"] == 3
    assert stats["portfolio_trials"] == 3
    assert stats["cfo_trials"] == 0
    assert len(stats["trajectory"]) == 15
    assert stats["seconds"] == pytest.approx(stats["search_seconds"] + stats["post_seconds"])
    assert stats["seconds"] > stats["target_seconds"]
    assert stats["native_refit_seconds"] > 0
    assert (
        stats["native_refit_seconds"] + stats["selection_seconds"] + stats["extra_refit_seconds"]
        <= stats["post_seconds"]
    )
    prefix = stats["starts"]
    assert prefix["planned"] == prefix["dispatched"] == prefix["accepted"] == 3
    assert prefix["skipped"] == 0
    assert prefix["skipped_ids"] == []
    assert [event["trial_id"] for event in prefix["events"]] == [0, 1, 2]
    assert [event["learner"] for event in prefix["events"]] == list(LEARNERS)
    assert all(event["queue_position"] == 0 and event["valid"] for event in prefix["events"])
    assert [event["requested_id"] for event in prefix["events"]] == [
        Point.from_dict(learner, starts[learner][0]).id for learner in LEARNERS
    ]
    assert np.isfinite(model.predict(X)).all()


def test_only_measured_timing_history_reaches_the_controller(monkeypatch):
    X, y = make_classification(n_samples=120, n_features=6, random_state=701)
    nominal = 0.1
    seen = []

    def reserve(method, pilot, recent, n_trials, cost):
        seen.append((method, recent, n_trials, cost))
        return 2.0

    monkeypatch.setattr(timed, "reserve", reserve)
    timing = {"candidates": 3, "post_seconds": 0.012, "selection_seconds": 0.002}
    history = [timing | {"seconds": 0.12, "score": 500}, {"seconds": 0.01, "score": -1000}]
    _, stats = cost_portfolio_fit.fit(
        X,
        y,
        metric="roc_auc",
        seed=42,
        starts={},
        budget=BUDGET | {"seconds_per_fit": nominal},
        history=history,
    )
    assert seen == [("vote", [timing], 3, 0.0)]
    assert stats["target_seconds"] == timed.allowance(nominal, history)
    assert stats["starts"] == {
        "planned": 0,
        "dispatched": 0,
        "accepted": 0,
        "skipped": 0,
        "events": [],
        "skipped_ids": [],
    }


def test_invalid_or_mismatched_starts_raise_and_restore_the_adapter(monkeypatch):
    X, y = make_classification(n_samples=120, n_features=6, random_state=701)
    starts = load_portfolio(PORTFOLIO).starts("binary", 3)
    options = {"metric": "roc_auc", "seed": 42, "budget": BUDGET, "history": []}
    original = automl._TrialSearch
    invalid = deepcopy(starts)
    invalid["rf"][0]["n_estimators"] = 130
    with pytest.raises(ValueError, match="Invalid or filtered starting point for rf"):
        cost_portfolio_fit.fit(X, y, starts=invalid, **options)
    assert automl._TrialSearch is original

    # A reported configuration different from the one requested must fail
    # even if FLAML accepted the queues at initialization.
    run = tune.run

    def change_dispatch(*args, **kwargs):
        analysis = run(*args, **kwargs)
        analysis.trials[-1].last_result["config"]["n_estimators"] = 26
        return analysis

    monkeypatch.setattr(tune, "run", change_dispatch)
    with pytest.raises(RuntimeError, match="Unexpected FLAML dispatch at portfolio trial 0"):
        cost_portfolio_fit.fit(X, y, starts=starts, **options)
    assert automl._TrialSearch is original
