"""Exercise shortlist-only repeat fits and their recorded trial costs."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from benchmarks.shortlist import replay
from benchmarks.study105.repeat import repeat_blocks
from flaml_ensemble._starts import LEARNERS, starting_points


@pytest.mark.parametrize(
    "metric,kind,counts",
    [
        ("roc_auc", "binary", [75, 25]),
        ("log_loss", "multiclass", [50, 30, 20]),
        ("rmse", "regression", None),
    ],
)
def test_fresh_replay_matches_archived_predictions_for_overlapping_trials(metric, kind, counts):
    rng = np.random.default_rng(42)
    target = np.repeat(np.arange(len(counts)), counts) if counts else rng.normal(size=100)
    frame = pd.DataFrame(
        {
            "numeric": target + rng.normal(size=100),
            "category": pd.Categorical(rng.choice(["blue", "green", "red", None], 100)),
        }
    )
    frame.loc[2:8, "numeric"] = np.nan
    starts = starting_points("cost-six", kind, 18, LEARNERS, {"learner_selector": "roundrobin"})
    trace = [(learner, {}, starts[learner][i % 2]) for i in range(6) for learner in LEARNERS]
    archive = repeat_blocks(frame, target, metric, trace, seed=42, ceiling=0)
    fresh = replay.Replay(frame, target, metric, trace, seed=42)
    assert fresh.verify(archive) == 0

    indices = [12, 17, 0, 7]
    blocks, seconds = fresh.get(indices)

    assert fresh.splits == archive["splits"]
    assert fresh.split_seeds == archive["split_seeds"]
    assert fresh.preparation > 0
    assert all(t > 0 for t in fresh.times.values())
    assert seconds == pytest.approx(fresh.preparation + sum(fresh.times.values()))
    assert list(fresh.times) == indices
    assert fresh.verify(archive) == 3
    for (prediction, observed, loss), (old_prediction, old_target, old_loss) in zip(
        blocks, archive["blocks"], strict=True
    ):
        assert prediction.shape[0] == len(indices)
        np.testing.assert_array_equal(observed, old_target)
        np.testing.assert_allclose(prediction[[0, 2, 3]], old_prediction[[12, 0, 7]], rtol=0, atol=1e-12)
        np.testing.assert_allclose(loss[[0, 2, 3]], old_loss[[12, 0, 7]], rtol=0, atol=1e-12)

    corrupt = deepcopy(archive)
    corrupt["blocks"][0][2][0] += 1e-8
    with pytest.raises(AssertionError):
        fresh.verify(corrupt)
    corrupt = deepcopy(archive)
    corrupt["split_seeds"][0] += 1
    with pytest.raises(AssertionError):
        fresh.verify(corrupt)


def test_replay_measures_only_requested_effective_trials_and_charges_cached_fits(monkeypatch):
    clock = 50.0
    fitted = []
    prepare = replay._prepare
    score = replay.ValidationMetric.loss

    def measured_prepare(*args):
        nonlocal clock
        clock += 0.125
        return prepare(*args)

    def measured_score(*args):
        nonlocal clock
        clock += 0.125
        return score(*args)

    class Model:
        def __init__(self, value):
            self.value = value

        def predict(self, x):
            return x["value"].to_numpy() + self.value

    def fit(config, x, y, task, learner, *, n_jobs, fit_kwargs):
        nonlocal clock
        assert n_jobs == 1 and fit_kwargs == {"is_retrain": True}
        np.testing.assert_array_equal(x["value"], y)
        trees = config["n_estimators"]
        fitted.append((learner, trees, tuple(y)))
        clock += trees * 0.25
        return Model(trees), 0.25

    monkeypatch.setattr(replay, "perf_counter", lambda: clock)
    monkeypatch.setattr(replay, "_prepare", measured_prepare)
    monkeypatch.setattr(replay.ValidationMetric, "loss", measured_score)
    monkeypatch.setattr(replay, "train_estimator", fit)
    target = np.arange(30, dtype=float)
    trace = [(LEARNERS[i % 3], {"n_estimators": 99}, {"n_estimators": i + 4}) for i in range(7)]
    fresh = replay.Replay(pd.DataFrame({"value": target}), target, "rmse", trace, seed=42)

    assert fresh.preparation == 0.25
    assert fresh.times == {} and fitted == []
    for invalid in ([0, 0], [1, -1], [1, len(trace)], [1, True], [1, 0.0]):
        with pytest.raises(ValueError):
            fresh.get(invalid)
    assert fitted == []
    empty, seconds = fresh.get([])
    assert seconds == fresh.preparation
    assert all(pred.shape == (0, len(y)) and loss.shape == (0,) for pred, y, loss in empty)

    first, first_clock = fresh.get([np.int64(5), 1])
    second, second_clock = fresh.get(iter([1, 3, 5]))
    _, cached_clock = fresh.get([5])

    assert fresh.times == {5: 4.75, 1: 2.75, 3: 3.75}
    assert all(type(index) is int for index in fresh.times)
    assert first_clock == 7.75 and second_clock == 11.5 and cached_clock == 5
    assert [(learner, trees) for learner, trees, _ in fitted] == [
        (trace[i][0], i + 4) for i in (5, 1, 3) for _ in range(2)
    ]
    for split, ((pred, y, loss), (new_pred, new_y, new_loss)) in enumerate(zip(first, second, strict=True)):
        np.testing.assert_array_equal(pred, y + np.array([[9], [5]]))
        np.testing.assert_array_equal(new_pred, y + np.array([[5], [7], [9]]))
        np.testing.assert_array_equal(y, new_y)
        np.testing.assert_array_equal(loss, [9, 5])
        np.testing.assert_array_equal(new_loss, [5, 7, 9])
        for _, _, train in fitted[split::2]:
            assert not set(train).intersection(y)
