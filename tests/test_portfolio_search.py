"""Integration checks for the sequential FLAML 3.1.0 trial stream."""

import json
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression

from flaml_ensemble._capture import ValidationMetric
from flaml_portfolio._search import Candidate, PortfolioSearch, matches_start, retain


def queues(kind):
    extra = {} if kind == "regression" else {"criterion": "gini"}
    starts = {
        name: [dict(n_estimators=n, max_features=0.6, max_leaves=8, **extra) for n in (6, 12)]
        for name in ("rf", "extra_tree")
    }
    starts["lgbm"] = [
        {
            "n_estimators": n,
            "num_leaves": 8,
            "min_child_samples": 8,
            "learning_rate": 0.1,
            "log_max_bin": 8,
            "colsample_bytree": 1.0,
            "reg_alpha": 0.0009765625,
            "reg_lambda": 1.0,
        }
        for n in (6, 12)
    ]
    return starts


@pytest.mark.parametrize("kind,k", [("binary", 2), ("multiclass", 3), ("regression", 0)])
def test_six_starts_then_cfo(kind, k):
    opts = {"n_samples": 240, "n_features": 10, "random_state": 8}
    X, y = make_classification(**opts, n_informative=6, n_classes=k) if k else make_regression(**opts)
    points = queues(kind)
    copy = deepcopy(points)
    search = PortfolioSearch().run(X, y, kind=kind, starts=points, max_iter=9, seed=42)
    assert points == copy
    rows = search.trial_log
    assert len(rows) == search.modelcount == 9
    assert [r["learner"] for r in rows[:6]] == ["rf", "extra_tree", "lgbm"] * 2
    assert [r["dispatched"]["n_estimators"] for r in rows[:6]] == [6, 6, 6, 12, 12, 12]
    assert [r["phase"] for r in rows] == ["portfolio"] * 6 + ["cfo"] * 3
    assert [r["queue_position"] for r in rows] == [0] * 3 + [1] * 3 + [None] * 3
    assert all(r["seconds"] >= 0 and r["valid"] for r in rows)
    assert min(r["loss"] for r in rows) == search.best_loss
    assert search.pool == [] and not hasattr(search._state, "X_train")
    json.dumps(rows, allow_nan=False)


def test_capture_invariants():
    assert matches_start({"max_features": 0.6}, {"max_features": 0.5999999999999999})
    assert not matches_start({"max_features": 0.6}, {"max_features": 0.5})
    assert not matches_start({"n_estimators": 6}, {"n_estimators": 6, "unknown": 0})
    assert not matches_start({"n_estimators": 6}, {"n_estimators": 6.0})
    pool = []
    for i, (name, n, loss) in enumerate(
        [("rf", 4, 0.5), ("rf", 4, 0.4), ("rf", 4, 0.4), ("extra_tree", 4, 0.4), ("rf", 5, 0.8)]
    ):
        retain(pool, Candidate(i, name, {"n_estimators": n}, loss, np.zeros(4)), 2)
    assert [p.trial_id for p in pool] == [1, 3]
    assert pool[0].config["n_estimators"] == 4


def test_rejected_start():
    X, y = make_regression(n_samples=150, n_features=10, random_state=8)
    starts = queues("regression")
    starts["rf"][0]["max_leaves"] = 100000
    with pytest.raises(ValueError, match="start"):
        PortfolioSearch().run(X, y, kind="regression", starts=starts, max_iter=9, seed=42)


def test_mismatched_dispatch_releases_buffers(monkeypatch):
    X, y = make_classification(n_samples=130, n_features=10, random_state=8)
    search = PortfolioSearch()
    original = search._update_search_state

    def change(state, result, used):
        result["config"]["max_features"] = 0.5
        original(state, result, used)

    monkeypatch.setattr(search, "_update_search_state", change)
    with pytest.raises(RuntimeError, match="dispatch"):
        search.run(X, y, kind="binary", starts=queues("binary"), max_iter=9, seed=42)
    assert not search.pool and not hasattr(search._state, "X_train")


def test_capture_fold_alignment_and_invalid_predictions():
    class Fixed:
        def predict(self, X):
            return np.array([3.0, 1.0])

    metric = ValidationMetric("rmse", None, 2)
    X = pd.DataFrame({"n": [1.0, 2.0]})

    def add(X, weights):
        metric(X, np.array([1.0, 2.0]), Fixed(), None, None, None, weights, None, {}, None, None)

    add(X, None)
    with pytest.raises(RuntimeError, match="Expected 2"):
        metric.finish_trial(True)
    with pytest.raises(RuntimeError, match="changed"):
        add(X.iloc[::-1], None)
    with pytest.raises(RuntimeError, match="changed"):
        add(X, np.ones(2))
    Fixed.predict = lambda self, X: np.array([np.nan, 1.0])
    add(X, None)
    assert metric.finish_trial(False) is None
    assert not metric.pending
