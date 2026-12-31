"""Reproducibility and leakage checks for the matched-start benchmark."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import log_loss, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import KFold

from benchmarks.specialists import regions, replay, report, selection
from flaml_ensemble.selection import select_ensemble


@pytest.mark.parametrize("metric", ["roc_auc", "rmse", "log_loss"])
@pytest.mark.parametrize("blocks", [[300], [90, 100, 110]])
def test_selector_matches_reference(metric, blocks):
    rng = np.random.default_rng(42)
    if metric == "rmse":
        y = rng.normal(size=300)
        pred = rng.normal(size=(8, 300))
        measure = root_mean_squared_error
    else:
        classes = 2 if metric == "roc_auc" else 4
        y = rng.integers(classes, size=300)
        pred = rng.dirichlet(np.ones(classes), size=(8, 300))
        measure = (lambda t, p: roc_auc_score(t, p[:, 1])) if classes == 2 else log_loss

    def score(p):
        return np.mean(
            [measure(y[idx], p[idx]) for idx in np.split(np.arange(len(y)), np.cumsum(blocks)[:-1])]
        )

    result = select_ensemble(
        pred, score, maximize=metric == "roc_auc", classification=metric != "rmse", iterations=8
    )
    expected = np.zeros(len(pred))
    expected[list(result.indices)] = result.weights
    np.testing.assert_allclose(selection.greedy(pred, y, metric, 8, blocks), expected)


def test_temperature_excludes_the_whole_validating_fold():
    rng = np.random.default_rng(13)
    y = rng.integers(3, size=90)
    p = rng.dirichlet([1, 1, 1], size=(4, len(y)))
    original, temps = selection.temperature_library(p, y)
    assert np.all(temps[:4] == 1)
    np.testing.assert_allclose(original.sum(axis=2), 1)
    for _, test in KFold(3, shuffle=True, random_state=701).split(y):
        modified = y.copy()
        modified[test] = (modified[test] + 1) % 3
        changed, _ = selection.temperature_library(p, modified)
        np.testing.assert_allclose(original[:, test], changed[:, test])


def test_regional_voting_finds_helpful_specialists_and_predicts_without_labels():
    n = 400
    x = pd.DataFrame({"value": np.arange(n)})
    y = np.zeros(n)
    side = (x.value.to_numpy() >= 200).astype(float)
    p = np.stack([side, 1 - side])
    lib = {"x": x, "y": y, "blocks": [n], "validation": p, "losses": [0.71, 0.71]}
    global_fit, static, local = (selection.fit(lib, 2, "rmse", m) for m in "BDE")
    assert local.split == static.static_partition == ("value", 199.5, 0.5)
    assert static.split is None and np.all(np.asarray(local.alpha) > 0)
    assert np.all(np.asarray(local.alpha) < 1)
    np.testing.assert_allclose(local.weights.sum(axis=1), 1)
    predictions = {0: p[0], 1: p[1]}
    assert np.mean(local.predict(predictions, x) ** 2) < np.mean(global_fit.predict(predictions, x) ** 2)
    assert regions.choose_partition(x.iloc[:100], p[:, :100], y[:100], None, "rmse") is None


def test_shrinkage_and_calibration_can_be_combined_with_cv():
    rng = np.random.default_rng(12)
    n = 480
    y = rng.integers(3, size=n)
    p = rng.dirichlet([1, 2, 1], size=(8, n))
    lib = {
        "x": pd.DataFrame({"x": np.arange(n)}),
        "y": y,
        "blocks": [160] * 3,
        "validation": p,
        "losses": np.ones(8),
    }
    combo = selection.fit(lib, 8, "log_loss", "CFGE")
    assert np.all(combo.weights >= 0)
    out = combo.predict({i: p[i] for i in combo.members}, lib["x"])
    np.testing.assert_allclose(out.sum(axis=1), 1)


def test_refinement_stays_on_support_and_improves_rmse():
    y = np.arange(100, dtype=float)
    p = np.stack([y + 1, y - 3, y])
    w = np.array([0.5, 0.5, 0])
    result = selection.refine(w, p, y, "rmse", [100])
    np.testing.assert_allclose(result, [0.75, 0.25, 0], atol=1e-6)


def test_budget_matching_ignores_scores_and_compensates_for_trial_size():
    curves = [{6: {"seconds": 8}, 7: {"seconds": 11}}, {6: {"seconds": 9}, 7: {"seconds": 12}}]
    assert replay.match(curves, [10, 10]) == [7, 6]
    for curve in curves:
        curve[6]["score"] = 100
        curve[7]["score"] = 0
    assert replay.match(curves, [10, 10]) == [7, 6]
    fields = ("x", "y", "blocks", "validation", "losses", "times", "ids", "refit")
    train = dict.fromkeys(fields)
    assert replay.training_library(train | {"test_pred": 1, "test_y": 0}) == train


def test_freeze_filters_unstable_changes_and_breaks_regional_ties():
    assert (
        report.decide({"C": [1, -1, 1], "E": [1, 1, 1], "D": [3, 1, -1], "G": [-3, 1, 1], "F": [0, 1, 1]})
        == "CFD"
    )
    assert report.decide({"D": [1, 1, 0], "E": [0, 1, 2]}) == "E"
    assert report.decide({"C": [0, 0, 3], "G": [1, 1, -2]}) == "B"


def test_tied_roc_scores_match_reference_to_the_last_bit():
    rng = np.random.default_rng(2026)
    y = rng.integers(2, size=47)
    positive = rng.integers(5, size=(12, len(y))) / 4
    positive[0] = 0.5
    pred = np.stack([1 - positive, positive], axis=2)
    losses = [1.0 - roc_auc_score(y, col) for col in positive]
    np.testing.assert_array_equal(selection.auc_loss(positive, y), losses)

    def auc(p):
        return 1.0 - (1.0 - roc_auc_score(y, p[:, 1]))

    ref = select_ensemble(pred, auc, maximize=True, classification=True, iterations=12)
    w, order = selection.greedy(pred, y, "roc_auc", 12, with_order=True)
    assert order == ref.indices
    np.testing.assert_array_equal(w[list(order)], ref.weights)


def test_combination_preserves_the_reference_weighted_vote_order():
    from flaml_ensemble.voting import WeightedVote

    class Classifier:
        classes_ = np.arange(2)

        def __init__(self, probabilities):
            self.probabilities = probabilities

        def predict_proba(self, x):
            return self.probabilities

    order = (2, 0, 3, 1)
    weights = np.array([1.0, 2.0, 3.0, 5.0]) / 11
    positive = np.array([[0.4, 0.7], [0.3, 0.5], [0.5, 0.4], [0.4, 0.2]])
    predictions = np.stack([1 - positive, positive], axis=2)
    x = pd.DataFrame({"value": [1, 2]})
    ref = WeightedVote(
        [Classifier(predictions[i]) for i in order], weights[list(order)], classes=np.arange(2)
    )
    combination = selection.Combination(np.arange(4), np.ones(4), weights[None], order=order)
    np.testing.assert_array_equal(combination.predict(predictions, x), ref.predict_proba(x))


def test_decision_uses_fixed_trials_only():
    rows = []
    for metric in report.KINDS:
        for size in report.STARTS:
            for regime in ("trials", "time"):
                for arm in "BCDEFG":
                    better = arm in ("CF" if regime == "trials" else "DEG")
                    baseline = 0.6
                    change = 0.02 if metric == "roc_auc" else -0.02
                    rows.append(
                        {
                            "metric": metric,
                            "size": size,
                            "regime": regime,
                            "key": metric,
                            "arm": arm,
                            "score": baseline + change if better else baseline,
                        }
                    )
    assert report.choose(pd.DataFrame(rows))["recipe"] == {
        "binary": "CF",
        "multiclass": "CF",
        "regression": "C",
    }


def test_case_sensitivity_keeps_all_seeds_and_paired_folds():
    from benchmarks.specialists.tables import case_sensitivity

    rows = []
    for key in ["one", "two"]:
        for fold, seed in report.CASES:
            for arm in "AH":
                missing = arm == "H" and seed == 42 and (key == "two" or fold == 0)
                rows.append(
                    {
                        "metric": "roc_auc",
                        "key": key,
                        "arm": arm,
                        "regime": "time",
                        "size": 3,
                        "fold": fold,
                        "seed": seed,
                        "score": 0.8 if arm == "H" else 0.6,
                        "seconds": 2.0 if missing else 1.0,
                    }
                )
    assert case_sensitivity(pd.DataFrame(rows), 3) == (9, 12, 1, "1/0/0")


def test_offline_page_escapes_data_and_does_not_fetch_dependencies():
    from benchmarks.specialists.explore import render

    html = render({"dev": {"example": "</script><script>unexpected()"}})
    assert "</script><script>unexpected()" not in html
    assert "__RESULTS__" not in html
    assert "<script src=" not in html
