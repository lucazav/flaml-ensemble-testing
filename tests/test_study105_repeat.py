"""Check repeated holdout replay, preprocessing and prefix timing."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import log_loss, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from benchmarks.study105 import repeat
from flaml_ensemble._starts import LEARNERS, starting_points


@pytest.mark.parametrize(
    "metric,kind,counts",
    [
        ("roc_auc", "binary", [75, 25]),
        ("log_loss", "multiclass", [50, 30, 20]),
        ("rmse", "regression", None),
    ],
)
def test_repeat_refits_all_learners_with_class_aligned_validation(metric, kind, counts):
    rng = np.random.default_rng(42)
    target = np.repeat(np.arange(len(counts)), counts) if counts else rng.normal(size=100)
    frame = pd.DataFrame(
        {
            "numeric": target + rng.normal(size=100),
            "categorical": pd.Categorical(rng.choice(["blue", "green", "red", None], 100)),
            "object": rng.choice(["yes", "no", None], 100),
        }
    )
    frame.loc[2:8, "numeric"] = np.nan
    original = frame.copy(deep=True)
    starts = starting_points("cost-six", kind, 15, LEARNERS, {"learner_selector": "roundrobin"})
    trace = [(learner, {}, starts[learner][i % 2]) for i in range(5) for learner in LEARNERS]

    result = repeat.repeat_blocks(frame, target, metric, trace, seed=42, ceiling=0)
    again = repeat.repeat_blocks(frame, target, metric, trace, seed=42, ceiling=0)

    assert len(result["times"]) == 15
    assert np.all(np.diff(result["times"]) > 0)
    assert result["splits"] == again["splits"]
    assert len(set(result["splits"])) == 2
    assert len(result["blocks"]) == 2
    pd.testing.assert_frame_equal(frame, original)
    for (pred, observed, losses), other, split_seed in zip(
        result["blocks"], again["blocks"], result["split_seeds"], strict=True
    ):
        _, valid = train_test_split(
            np.arange(100),
            test_size=0.2,
            random_state=split_seed,
            stratify=target if counts else None,
        )
        np.testing.assert_array_equal(observed, target[valid])
        np.testing.assert_array_equal(pred, other[0])
        if counts:
            np.testing.assert_array_equal(np.bincount(observed), np.asarray(counts) // 5)
            assert pred.shape == (15, 20, len(counts))
            np.testing.assert_allclose(pred.sum(axis=2), 1)
        if metric == "roc_auc":
            expected = [1 - roc_auc_score(observed, item[:, 1]) for item in pred]
        elif metric == "log_loss":
            expected = [log_loss(observed, item) for item in pred]
        else:
            assert pred.shape == (15, 20)
            expected = [root_mean_squared_error(observed, item) for item in pred]
        np.testing.assert_allclose(losses, expected)


@pytest.mark.parametrize("ceiling,expected_trials", [(0, 15), (12, 16), (100, 20)])
def test_repeat_charges_both_effective_fits_and_preprocessing(monkeypatch, ceiling, expected_trials):
    clock = 50.0
    fitted = []
    prepare = repeat._prepare
    score = repeat.ValidationMetric.loss

    def measured_prepare(*args):
        nonlocal clock
        clock += 0.125
        return prepare(*args)

    def measured_score(*args):
        nonlocal clock
        clock += 0.125
        return score(*args)

    class Model:
        def predict(self, x):
            return x["value"].to_numpy()

    def fit(config, x, y, task, learner, *, n_jobs, fit_kwargs):
        nonlocal clock
        assert n_jobs == 1 and fit_kwargs == {"is_retrain": True}
        np.testing.assert_array_equal(x["value"], y)
        actual_train = tuple(y)
        fitted.append((learner, config, actual_train))
        clock += 0.25
        return Model(), 0.25

    monkeypatch.setattr(repeat, "perf_counter", lambda: clock)
    monkeypatch.setattr(repeat, "_prepare", measured_prepare)
    monkeypatch.setattr(repeat.ValidationMetric, "loss", measured_score)
    monkeypatch.setattr(repeat, "train_estimator", fit)
    y = np.arange(30, dtype=float)
    trace = [(LEARNERS[i % 3], {"n_estimators": 99}, {"n_estimators": i + 4}) for i in range(20)]

    result = repeat.repeat_blocks(pd.DataFrame({"value": y}), y, "rmse", trace, seed=1, ceiling=ceiling)

    assert result["times"] == [0.25 + 0.75 * i for i in range(1, expected_trials + 1)]
    assert [(name, config) for name, config, _ in fitted] == [
        (name, config) for name, _, config in trace[:expected_trials] for _ in range(2)
    ]
    assert fitted[0][2] != fitted[1][2]
    for i, (pred, observed, losses) in enumerate(result["blocks"]):
        for _, _, train in fitted[i::2]:
            assert not set(train).intersection(observed)
        np.testing.assert_array_equal(pred, np.tile(observed, (expected_trials, 1)))
        np.testing.assert_array_equal(losses, np.zeros(expected_trials))


def test_repeat_preprocessing_learns_only_from_its_fit_rows():
    data = pd.DataFrame(
        {
            "category": pd.Categorical(["low", "high", "low", "held-out", "low"]),
            "number": [1.0, 3.0, 2.0, 1000.0, np.nan],
        }
    )
    target = np.arange(5, dtype=float)
    task = repeat.task_factory("regression", data, target)
    with pytest.warns(UserWarning, match="values unseen at fit time"):
        train, _, valid, _ = repeat._prepare(data, target, np.arange(3), np.arange(3, 5), task)
    assert "held-out" not in train["category"].cat.categories
    assert "held-out" not in valid["category"].cat.categories
    assert valid["category"].tolist() == ["__NAN__", "low"]
    np.testing.assert_array_equal(valid["number"], [1000, 2])

    data = pd.DataFrame({"number": [1, 1, 1, 2, 1]})
    train, _, valid, _ = repeat._prepare(data, target, np.arange(3), np.arange(3, 5), task)
    np.testing.assert_array_equal(train.to_numpy(), np.zeros((3, 1)))
    np.testing.assert_array_equal(valid.to_numpy(), np.zeros((2, 1)))
