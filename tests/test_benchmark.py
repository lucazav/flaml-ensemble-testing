import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import StackingClassifier

from benchmarks import run
from benchmarks.summary import METHODS, summarize


@pytest.mark.parametrize("metric", ["roc_auc", "log_loss", "rmse"])
def test_fold_fits_isolated_training_rows_and_scores_held_out_rows(metric):
    X = pd.DataFrame({"row": range(6), "category": pd.Categorical(list("ababab"))}, index=range(6, 12))
    labels = ["a", "z"] if metric == "roc_auc" else ["a", "b", "z"]
    y = np.arange(6.0) if metric == "rmse" else np.array(labels * (6 // len(labels)))
    train, test = np.array([3, 5, 4]), np.array([2, 0, 1])
    options = []

    class Baseline:
        classes_ = np.array(labels[::-1])
        best_estimator = "rf"
        best_loss = 0.125
        best_config = None
        modelcount = 15

        def fit(self, X_train, y_train, **kwargs):
            assert X_train.index.equals(pd.RangeIndex(3))
            assert X_train["row"].tolist() == train.tolist()
            assert isinstance(X_train["category"].dtype, pd.CategoricalDtype)
            np.testing.assert_array_equal(y_train, y[train])
            assert "X_val" not in kwargs and "y_val" not in kwargs
            options.append(kwargs)
            X_train.loc[0, "row"] = -1
            y_train[0] = y_train[1]

        def predict(self, X_test, **kwargs):
            assert X_test.index.equals(pd.RangeIndex(3))
            rows = X_test["row"].to_numpy(copy=True)
            np.testing.assert_array_equal(rows, test)
            X_test.loc[0, "row"] = -1
            return rows

        def predict_proba(self, X_test, **kwargs):
            rows = self.predict(X_test, **kwargs)
            return np.array([[float(label == y[row]) for label in self.classes_] for row in rows])

    class Adapter(Baseline):
        classes_ = np.array(labels)
        n_trials_ = 15
        n_candidates_ = 15
        trajectory_ = [0] * 15
        single_score_ = 0.875 if metric == "roc_auc" else 0.125
        vote_score_ = single_score_
        chosen_strategy_ = "single"
        search_seconds_ = 0.1
        selection_seconds_ = 0.2
        refit_seconds_ = 0.3
        selection_positions_ = 2

        def __init__(self):
            self.automl_ = Baseline()
            self.members_ = [{"trial_id": 0, "learner": "rf", "weight": 1.0, "count": 2}]

    record = run._fit_fold(X, y, train, test, metric, Baseline(), Adapter())
    expected = 1.0 if metric == "roc_auc" else 0.0
    assert record["scores"] == pytest.approx(dict.fromkeys(METHODS, expected))
    assert record["baseline_agreement"] == {
        "same_learner": True,
        "same_score": True,
        "same_predictions": True,
        "max_abs_prediction_difference": 0.0,
    }
    assert record["validation_scores"]["baseline"] == record["validation_scores"]["single"]
    assert record["same_best_config"]
    assert record["repeated_selections"] == 1
    assert options[0].pop("ensemble") is False
    assert options[0] == options[1]
    np.testing.assert_array_equal(X["row"], range(6))


def _successful(scores, **fields):
    return {
        "status": "ok",
        "scores": dict(zip(METHODS, scores, strict=True)),
        "seconds": {"baseline_fit": 0.2, "adapter_fit": 0.3},
        "model_counts": {"baseline": 1, "single": 1, "vote": 2, "auto": 1},
        "selection_positions": 3,
        "repeated_selections": 1,
        "chosen_strategy": "single",
        "baseline_agreement": dict.fromkeys(("same_learner", "same_score", "same_predictions"), True),
        **fields,
    }


def test_summary_orients_deltas_and_ranks_and_excludes_incomplete_tasks_from_task_counts():
    tasks = [
        {"task_id": 1, "metric": "roc_auc"},
        {"task_id": 2, "metric": "log_loss"},
        {"task_id": 3, "metric": "rmse"},
        {"task_id": 4, "metric": "rmse"},
    ]
    records = [
        _successful([0.60, 0.60, 0.80, 0.80], task_id=1),
        _successful([0.60, 0.60, 0.60 + 1e-11, 0.60], task_id=1),
        _successful([0.80, 0.80, 0.60, 0.60], task_id=2),
        _successful([0.80, 0.80, 1.00, 0.80], task_id=2),
        _successful([10.0, 10.0, 15.0, 10.0], task_id=3),
        {"status": "error", "task_id": 3},
        {"status": "unavailable", "task_id": 4},
    ]
    report = summarize(tasks, records, folds=[0, 1])
    assert [task["completed_folds"] for task in report["by_task"]] == [2, 2, 1, 0]
    assert report["by_task"][0]["comparisons"]["vote"]["mean_delta"] == pytest.approx(0.10)
    assert report["by_task"][1]["comparisons"]["vote"]["mean_delta"] == pytest.approx(0)
    overall = report["overall"]
    assert overall["fold_win_tie_loss"]["vote"] == {"wins": 2, "ties": 1, "losses": 2}
    assert overall["task_win_tie_loss"]["vote"] == {"wins": 1, "ties": 1, "losses": 0}
    assert overall["mean_ranks"] == {"baseline": 2.875, "single": 2.875, "vote": 2.375, "auto": 1.875}
    assert "means" not in overall


def test_resume_preserves_fold_ids_and_retries_errors(tmp_path, monkeypatch):
    for key in run.THREAD_ENV:
        monkeypatch.setenv(key, "1")
    calls = []
    fingerprint = "fingerprint-1"

    def load(*_):
        return None, None, {0: None, 1: None}, fingerprint

    def job(task_id, fold, metric, cache_dir, data_fingerprint, control):
        assert (task_id, metric, data_fingerprint, control) == (146818, "roc_auc", fingerprint, "single")
        calls.append(fold)
        if calls == [0, 1]:
            raise RuntimeError("recoverable")
        return _successful([0.5] * 4)

    monkeypatch.setattr(run, "_task_data", load)
    monkeypatch.setattr(run, "_run_job", job)
    output = tmp_path / "result.json"
    args = [
        "--workers",
        "1",
        "--tasks",
        "146818",
        "--folds",
        "0",
        "1",
        "--run-cache",
        str(tmp_path / "cache"),
    ]
    args += ["--output", str(output)]
    assert run.main(args) == 1
    partial = json.loads(output.read_text())
    assert [record["status"] for record in partial["records"]] == ["ok", "error"]
    assert run.main(args) == 0
    complete = json.loads(output.read_text())
    assert [record["id"] for record in partial["records"]] == [record["id"] for record in complete["records"]]
    assert complete["records"][1]["attempts"] == 2
    assert complete["records"][1]["errors"] == [
        {"attempt": 1, "type": "RuntimeError", "message": "recoverable"}
    ]
    assert run.main(args) == 0
    assert calls == [0, 1, 1]
    fingerprint = "fingerprint-2"
    assert run.main(args) == 0
    assert calls == [0, 1, 1, 0, 1]


def test_describe_native_stack_and_validate_that_it_fitted():
    stack = StackingClassifier(
        [("rf", DummyClassifier()), ("extra_tree", DummyClassifier())], passthrough=False, n_jobs=1
    )
    control = SimpleNamespace(model=stack)
    with pytest.raises(RuntimeError, match="did not fit a native stack"):
        run._stack_metadata(control)
    stack.fit(np.arange(20).reshape(-1, 1), np.array([0, 1] * 10))
    assert run._stack_metadata(control) == {
        "learners": ["rf", "extra_tree"],
        "passthrough": False,
        "meta_learner": "LogisticRegression",
        "search_metadata_source": "pre_stack_winner",
    }
