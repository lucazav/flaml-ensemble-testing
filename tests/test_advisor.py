"""Training-only checks for the checkout's recommendation workflow."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression

from benchmarks import advisor


@pytest.mark.parametrize(
    "task,labels,kind,metric,vote",
    [
        ("classification", ["a", "b"], "binary", "roc_auc", "three"),
        ("classification", [1, 2, 3], "multiclass", "log_loss", "three"),
        ("regression", [1, 2, 3], "regression", "rmse", "six"),
    ],
)
def test_profile_uses_declared_task_and_flags_duplicate_rows(task, labels, kind, metric, vote):
    X = pd.DataFrame({"a": [1, 2, 1, 4, 5, 6], "b": [0, 1, 0, np.nan, 0, 0]})
    profile = advisor.profile_training(X, np.resize(labels, 6), task=task)
    assert (profile["kind"], profile["metric"], profile["preferred_vote"]) == (kind, metric, vote)
    assert profile["duplicate_rows"] == 2
    assert profile["rows_with_missing"] == 1
    assert profile["min_class_count"] == (None if kind == "regression" else 6 // len(labels))


def test_pilot_rejects_unconfirmed_iid_and_rare_labels_before_fitting():
    X = np.arange(240).reshape(120, 2)
    y = [0] * 116 + [1] * 4
    with pytest.raises(ValueError, match="iid"):
        advisor.compare_on_training(X, y, task="classification", iid=False)
    with pytest.raises(ValueError, match="class"):
        advisor.compare_on_training(X, y, task="classification", iid=True)


def test_profile_rejects_misaligned_labels_and_constant_regression():
    X = pd.DataFrame({"a": np.arange(20)})
    with pytest.raises(ValueError, match="index"):
        advisor.profile_training(X, X.a.iloc[::-1], task="regression")
    with pytest.raises(ValueError, match="constant"):
        advisor.profile_training(X, np.ones(20), task="regression")


def test_repeated_seeds_do_not_count_as_replication():
    X, y = make_regression(n_samples=240, random_state=8)
    with pytest.raises(ValueError, match="seeds"):
        advisor.compare_on_training(X, y, task="regression", iid=True, seeds=(42, 42))


def test_target_copy_is_visible_before_running_a_pilot():
    X, y = make_classification(n_samples=120, random_state=8)
    X = pd.DataFrame(X).assign(outcome=y)
    assert advisor.profile_training(X, y, task="classification")["target_copies"] == ("outcome",)
    with pytest.raises(ValueError, match="target"):
        advisor.compare_on_training(X, y, task="classification", iid=True)


def test_fold_validation_rows_remain_disjoint_and_cover_every_row_once():
    X, y = make_classification(n_samples=120, weights=[0.1, 0.9], random_state=8)
    validation = []
    for train, valid in advisor._partitions(X, y, "binary", 3):
        assert not set(train).intersection(valid)
        assert set(y[valid]) == {0, 1}
        validation.extend(valid)
    assert sorted(validation) == list(range(len(y)))


def test_pilot_fits_independent_procedures_on_the_same_training_folds():
    X, y = make_classification(n_samples=240, n_classes=3, n_informative=6, random_state=3)
    X = pd.DataFrame(X, index=np.arange(100, 340))
    y = pd.Series(np.array(["c", "a", "b"])[y], index=X.index)
    original = X.copy()
    report = advisor.compare_on_training(
        X, y, task="classification", iid=True, max_trials=6, n_splits=2, seeds=(42, 137)
    )
    assert set(report.summary.index) == {"single", "cfo", "three", "stack"}
    assert report.choice in report.summary.index
    assert len(report.runs) == 16
    assert (report.runs.groupby(["fold", "seed"]).method.nunique() == 4).all()
    assert report.runs.trials.eq(6).all()
    assert report.runs.score.between(0, 40).all()
    assert report.runs.loc[report.runs.method == "three", "starts"].eq(3).all()
    pd.testing.assert_frame_equal(X, original)
    constrained = report.with_latency_limit(1e-9)
    assert constrained.runs is report.runs
    assert constrained.choice is None
    assert constrained.with_latency_limit(None).choice == report.choice
    with pytest.raises(ValueError, match="positive"):
        report.with_latency_limit(-1)
    model = report.refit(X, y)
    assert model.predict_proba(X.iloc[:2]).shape == (2, 3)


def test_time_target_charges_all_fits_and_abstains_when_even_six_trials_overrun():
    X, y = make_regression(n_samples=200, n_features=8, random_state=6)
    report = advisor.compare_on_training(
        X,
        y,
        task="regression",
        iid=True,
        methods=("cfo", "six"),
        n_splits=2,
        seeds=(42, 137),
        seconds_per_fit=1e-6,
    )
    assert report.runs.trials.eq(6).all()
    assert report.runs.loc[report.runs.method == "six", "starts"].eq(6).all()
    assert report.summary.fit_mean_s.gt(1e-6).all()
    assert report.choice is None
    with pytest.raises(ValueError, match="eligible"):
        report.refit(X, y)


def observations(challenger, baseline, *, latency=2):
    return pd.DataFrame(
        [
            {
                "method": method,
                "fold": fold,
                "seed": seed,
                "score": score,
                "fit_s": 1.0,
                "predict_ms": latency if method == "three" else 1.0,
            }
            for method, scores in [("single", [baseline] * 3), ("three", challenger)]
            for seed, score in enumerate(scores)
            for fold in (0, 1)
        ]
    )


@pytest.mark.parametrize(
    "metric,base,challenger,expected",
    [
        ("roc_auc", 0.9, [0.901, 0.901, 0.901], "single"),
        ("roc_auc", 0.9, [0.94, 0.9, 0.9], "single"),
        ("roc_auc", 0.9, [0.902, 0.902, 0.8], "single"),
        ("roc_auc", 0.9, [0.91, 0.902, 0.899], "three"),
        ("rmse", 100, [99, 99, 99], "single"),
        ("rmse", 100, [96, 98, 102], "three"),
        ("log_loss", 0.1, [0.0995, 0.0995, 0.0995], "single"),
        ("log_loss", 0.1, [0.09, 0.09, 0.09], "three"),
        ("rmse", 0, [0, 0, 0], "single"),
    ],
)
def test_promotion_requires_mean_margin_and_seed_majority(metric, base, challenger, expected):
    choice, _ = advisor._recommend(observations(challenger, base), metric, None, None)
    assert choice == expected


def test_latency_filter_runs_before_quality_comparison():
    runs = observations([0.97] * 3, 0.92)
    choice, summary = advisor._recommend(runs, "roc_auc", None, 1.5)
    assert choice == "single"
    assert not summary.loc["three", "eligible"]
    assert summary.loc["three", "predict_max_ms"] == 2


def test_one_fast_fit_does_not_hide_average_training_overrun():
    runs = observations([0.97] * 3, 0.92)
    runs.loc[runs.method == "three", "fit_s"] = [0.8, 1.2, 1.4] * 2
    choice, summary = advisor._recommend(runs, "roc_auc", 1.0, None)
    assert choice == "single"
    assert not summary.loc["three", "eligible"]


def test_contenders_inside_practical_margin_use_priority_not_loop_order():
    runs = observations([0.94] * 3, 0.92)
    extra = runs[runs.method == "three"].assign(method="six", score=0.9407)
    choice, _ = advisor._recommend(pd.concat([extra, runs]), "roc_auc", None, None)
    assert choice == "three"
