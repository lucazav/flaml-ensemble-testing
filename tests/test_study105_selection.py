import json

import numpy as np
import pytest

from benchmarks.study105.selection import ARMS, PAIR_CAP, REPEATED_ARMS, _stability, select
from flaml_ensemble._capture import Fold, ValidationMetric


def block(metric, predictions, target):
    classes = None if metric == "rmse" else np.arange(predictions.shape[2])
    target = np.asarray(target)
    scorer = ValidationMetric(metric, classes, 1)
    fold = Fold(target, None, None)
    losses = np.asarray([scorer.loss(fold, prediction) for prediction in predictions])
    return predictions, target, losses


def regression_block(values, n=5):
    predictions = np.broadcast_to(np.asarray(values, dtype=float)[:, None], (len(values), n))
    return block("rmse", predictions, np.zeros(n))


def test_reference_and_cached_greedy_select_identical_paths():
    rng = np.random.default_rng(42)
    for metric in ("rmse", "roc_auc", "log_loss"):
        if metric == "rmse":
            target = rng.normal(size=31)
            predictions = rng.normal(size=(8, len(target)))
        else:
            classes = 2 if metric == "roc_auc" else 4
            target = np.arange(31) % classes
            predictions = rng.uniform(size=(8, len(target), classes))
            predictions /= predictions.sum(axis=2, keepdims=True)
        predictions[2] = predictions[0]
        data = [block(metric, predictions, target)]
        reference, original = select("original", metric, data)
        accelerated, fast = select("fast", metric, data)
        np.testing.assert_array_equal(reference, accelerated)
        assert original["greedy"]["trajectory"] == fast["greedy"]["trajectory"]
        assert original["greedy"]["prefix_loss"] == fast["greedy"]["prefix_loss"]
        assert fast["greedy"]["selector"] == "accelerated"


def test_single_guard_switches_only_when_single_is_strictly_better():
    data = [regression_block(1 + np.arange(10) / 1000)]
    fast_weights, fast = select("fast", "rmse", data)
    guard_weights, guard = select("guard", "rmse", data)
    single_weights, single = select("single", "rmse", data)
    assert np.count_nonzero(fast_weights) > 1
    assert guard["guard"]["applied"]
    assert fast["validation_loss"] > guard["validation_loss"] == single["validation_loss"]
    np.testing.assert_array_equal(guard_weights, single_weights)

    tied = [regression_block(np.ones(10))]
    tie_weights, tie = select("guard", "rmse", tied)
    assert tie["single_trial"] == 0
    assert tie["greedy"]["trajectory"] == [0, 1, 2, 3, 4] + [0] * 5
    assert not tie["guard"]["applied"]
    np.testing.assert_array_equal(tie_weights, [0.2] * 5 + [0] * 5)

    near_tied = [regression_block(1e-8 * (1 + np.arange(10) * 1e-13))]
    _, near_tie = select("guard", "rmse", near_tied)
    assert near_tie["guard"]["ensemble_validation_loss"] > near_tie["single_validation_loss"]
    assert not near_tie["guard"]["applied"]

    relative_improvement = [regression_block(1e-8 * (1 + np.arange(10) * 1e-11))]
    _, guard_relative = select("guard", "rmse", relative_improvement)
    assert guard_relative["guard"]["applied"]


def test_optimization_support_keeps_greedy_member_outside_top_fifteen():
    values = 1 + np.arange(53) / 1000
    values[32] *= -1
    values[52] *= -1
    data = [regression_block(values)]
    _, fast = select("fast", "rmse", data)
    weights, continuous = select("continuous", "rmse", data)
    assert fast["active_trials"] == [0, 1, 2, 3, 4, 32]
    assert len(fast["greedy"]["trajectory"]) == 15
    assert continuous["optimization"]["support"] == list(range(15)) + [32]
    assert continuous["validation_loss"] < fast["validation_loss"]
    assert weights[52] == 0


def test_regression_correction_and_penalty_are_auditable_and_match_metric_arm():
    data = [regression_block([0.35, -0.65, 4])]
    fast, fast_details = select("fast", "rmse", data)
    continuous, continuous_details = select("continuous", "rmse", data)
    aware, _ = select("metric", "rmse", data)
    regularized, reg_details = select("regularized", "rmse", data)
    np.testing.assert_array_equal(continuous, aware)
    assert np.linalg.norm(regularized - fast) < np.linalg.norm(continuous - fast)
    assert continuous_details["validation_loss"] < reg_details["validation_loss"]
    assert reg_details["validation_loss"] < fast_details["validation_loss"]
    assert reg_details["optimization"]["accepted"]
    assert reg_details["optimization"]["surrogate"] == "mean_squared_error"


def test_auc_uses_seeded_pair_cap_and_checks_natural_validation_metric():
    rng = np.random.default_rng(18)
    target = np.tile([0, 1], 68)
    positive = rng.uniform(size=(5, len(target)))
    probabilities = np.stack((1 - positive, positive), axis=2)
    data = [block("roc_auc", probabilities, target)]
    _, fast = select("fast", "roc_auc", data)
    _, continuous = select("continuous", "roc_auc", data)
    aware_weights, aware = select("metric", "roc_auc", data)
    again_weights, again = select("metric", "roc_auc", data)
    assert continuous["optimization"]["surrogate"] == "brier"
    assert aware["optimization"]["surrogate"] == "pairwise_logistic"
    assert aware["optimization"]["pair_counts"] == [PAIR_CAP]
    assert aware["validation_loss"] <= fast["validation_loss"]
    assert continuous["validation_loss"] <= fast["validation_loss"]
    np.testing.assert_array_equal(aware_weights, again_weights)
    assert aware == again


def test_three_blocks_use_paired_stability_and_repeat_fit_without_double_counting():
    uneven_blocks = [
        regression_block([0.45, -0.55, 3], n=4),
        regression_block([0.45, -0.55, 3], n=5),
        regression_block([0.495, -1.005, 3], n=22),
    ]
    repeated, repeated_details = select("repeated", "rmse", uneven_blocks)
    _, optimized = select("repeat_reg", "rmse", uneven_blocks)
    stable, stable_details = select("stable", "rmse", uneven_blocks)
    assert optimized["optimization"]["accepted"]
    assert optimized["validation_loss"] < repeated_details["validation_loss"]
    stability = stable_details["stability"]
    assert stability["improved_folds"] == 2
    assert 0 < stability["mean_gain"] < stability["standard_error"]
    assert not stability["accepted"]
    np.testing.assert_array_equal(stable, repeated)
    assert repeated_details["validation_loss"] == np.mean(repeated_details["validation_fold_losses"])

    consistent_blocks = [regression_block([0.35, -0.65, 4], n) for n in (4, 5, 6)]
    repeated, _ = select("repeated", "rmse", consistent_blocks)
    stable, stable_details = select("stable", "rmse", consistent_blocks)
    assert stable_details["stability"]["accepted"]
    assert stable_details["stability"]["improved_folds"] == 3
    assert np.any(stable != repeated)


def test_stability_uses_metric_specific_tolerance():
    baseline = np.full(3, 1e-8)
    gains = np.full(3, 5e-14)
    auc = _stability("roc_auc", gains, baseline)
    assert auc["improved_folds"] == 0
    assert not auc["accepted"]
    for metric in ("rmse", "log_loss"):
        relative = _stability(metric, gains, baseline)
        assert relative["improved_folds"] == 3
        assert relative["accepted"]


def test_full_checks_single_after_accepting_stable_optimization():
    data = [regression_block(1 + np.arange(10) / 1000, n) for n in (4, 5, 6)]
    weights, full = select("full", "rmse", data)
    assert full["guard"]["applied"]
    assert full["stability"]["accepted"]
    assert full["selected"] == "single"
    np.testing.assert_array_equal(weights, [1] + [0] * 9)


@pytest.mark.parametrize("arm", ARMS)
def test_multiclass_arms_return_dense_weights_and_json_diagnostics(arm):
    rng = np.random.default_rng(105)
    target = np.tile(np.arange(3), 5)
    predictions = rng.dirichlet(np.ones(3), size=(3, len(target)))
    blocks = [block("log_loss", predictions, target)] * (3 if arm in REPEATED_ARMS else 1)
    weights, details = select(arm, "log_loss", blocks)
    assert weights.shape == (3,)
    assert weights.sum() == pytest.approx(1)
    assert np.all((weights == 0) | (weights >= 1e-9))
    assert details["active_trials"] == np.flatnonzero(weights).tolist()
    assert 1 <= details["effective_trials"] <= 3
    if "optimization" in details:
        assert details["optimization"]["surrogate"] == "negative_log_likelihood"
    json.dumps(details, allow_nan=False)
