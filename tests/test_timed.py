"""Small, offline checks for the matched-time runner."""

import json

import numpy as np
import pandas as pd
import pytest
from flaml import AutoML, tune
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score

from benchmarks import data, timed


def test_workload_and_timing_only_correction():
    assert set(timed.BUDGETS) == set(data.TASKS)
    assert len(timed.CASES) == 30
    assert set(timed.CASES) == {(fold, seed) for fold in range(10) for seed in timed.SEEDS}
    for task, budget in timed.BUDGETS.items():
        assert budget["name"] == data.TASKS[task][0]
        pilot = max(budget["pilot_seconds"][m] for m in timed.METHODS)
        # Allow midpoint rounding at the boundary of the pilot's 0.1 s bins.
        assert 1.1 * pilot - 1e-12 <= budget["seconds_per_fit"] <= max(0.8, 1.1 * pilot + 0.1)
    assert timed.allowance(1.0, []) == 1.0
    history = [{"seconds": 0.7, "score": -2000}]
    assert timed.allowance(1.0, history) == pytest.approx(1.1)
    history[0]["score"] = 2000
    assert timed.allowance(1.0, history) == pytest.approx(1.1)
    assert timed.allowance(1, history + [{"seconds": 1}] * 28) == pytest.approx(1.3)
    assert timed.allowance(1, [{"seconds": 20}]) == pytest.approx(0.35)


def test_reserve_accounts_for_the_candidate_cap_and_stack_cost():
    pilot = timed.BUDGETS[146818]["pilot_seconds"]
    history = [{"post_seconds": 0.3, "selection_seconds": 0.2, "candidates": 20, "cost_proxy": 1.0}]
    assert timed.reserve("single", pilot, history, 30, 0) == 0.3
    assert timed.reserve("vote", pilot, history, 25, 0) == pytest.approx(0.35)
    assert timed.reserve("vote", pilot, history, 90, 0) == pytest.approx(0.6)
    assert timed.reserve("stack", pilot, history, 30, 1.5) == pytest.approx(0.375)


@pytest.mark.parametrize("method", timed.METHODS)
def test_complete_native_fit_and_hook_restoration(method):
    X, y = make_classification(n_samples=240, n_features=6, random_state=10)
    originals = (AutoML._select_estimator, AutoML._search_sequential)
    # Force the minimum number of trials and compare with uninstrumented FLAML.
    budget = timed.BUDGETS[146818] | {"seconds_per_fit": 1e-6}
    model, stats = timed._fit(X[:200], y[:200], "roc_auc", method, 137, budget, [])
    assert (AutoML._select_estimator, AutoML._search_sequential) == originals
    assert stats["trials"] == timed.MIN_TRIALS
    assert stats["seconds"] == pytest.approx(stats["search_seconds"] + stats["post_seconds"])
    assert stats["seconds"] > stats["target_seconds"]
    reference = AutoML()
    reference.fit(
        X[:200],
        y[:200],
        **(
            timed.SETTINGS
            | {
                "task": "classification",
                "metric": "roc_auc",
                "seed": 137,
                "max_iter": timed.MIN_TRIALS,
                "ensemble": {"n_jobs": 1} if method == "stack" else False,
                "custom_hp": {
                    name: {
                        "n_estimators": {
                            "domain": tune.lograndint(4, 129),
                            "init_value": 4,
                            "low_cost_init_value": 4,
                        }
                    }
                    for name in timed.SETTINGS["estimator_list"]
                },
            }
        ),
    )
    options = {"strategy": "single"} if method == "vote" else {}
    np.testing.assert_allclose(model.predict_proba(X[200:], **options), reference.predict_proba(X[200:]))
    if method == "vote":
        assert stats["candidates"] == stats["trials"]
        assert stats["selection_seconds"] + stats["refit_seconds"] <= stats["post_seconds"]
    if method == "stack":
        assert stats["stack"]["meta_learner"] == "LogisticRegression"


def test_hook_restoration_on_failure(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("interrupted fit")

    monkeypatch.setattr(AutoML, "fit", fail)
    originals = (AutoML._select_estimator, AutoML._search_sequential)
    with pytest.raises(RuntimeError, match="interrupted fit"):
        timed._fit(None, None, "rmse", "single", 42, timed.BUDGETS[359930], [])
    assert (AutoML._select_estimator, AutoML._search_sequential) == originals


def test_permuted_columns_and_correct_binary_label():
    class Model:
        classes_ = np.array(["z", "a"])

        def predict_proba(self, X):
            return np.column_stack((X, 1 - X))

    p = np.array([0.3, 0.4, 0.8, 0.6])
    y = np.array(["a", "z", "z", "a"])
    value, _ = timed._evaluate(Model(), p, y, "roc_auc")
    assert value == roc_auc_score(y, p)


def test_resuming_a_partial_block_keeps_the_time_account_and_outer_rows_separate(tmp_path, monkeypatch):
    calls = []

    def fixture(*_):
        train, test = np.arange(6), np.arange(6, 9)
        return pd.DataFrame({"n": range(9)}), np.arange(9), {0: (train, test)}, "dataid"

    def fit(X, y, metric, method, seed, budget, history):
        np.testing.assert_array_equal(X["n"], np.arange(6))
        np.testing.assert_array_equal(y, X["n"])
        calls.append((seed, len(history)))
        return object(), {
            "seconds": 1.0,
            "target_seconds": timed.allowance(budget["seconds_per_fit"], history),
        }

    def evaluate(model, X, y, metric):
        np.testing.assert_array_equal(X["n"], [6, 7, 8])
        np.testing.assert_array_equal(y, X["n"])
        return 0.5, 0.01

    monkeypatch.setattr(timed, "_load", fixture)
    monkeypatch.setattr(timed, "_fit", fit)
    monkeypatch.setattr(timed, "_evaluate", evaluate)
    for count in (1, 3, 3):
        block = timed._block(359930, "single", count, tmp_path, tmp_path, "id")
    assert calls == [(42, 0), (137, 1), (2026, 2)]
    assert [r["seconds"] for r in block["rows"]] == [1, 1, 1]
    path = next((tmp_path / "id").glob("*.json"))
    path.write_text(json.dumps(list(reversed(block["rows"]))))
    with pytest.raises(ValueError, match="order"):
        timed._block(359930, "single", 3, tmp_path, tmp_path, "id")
