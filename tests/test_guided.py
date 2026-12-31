import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from flaml import CFO, AutoML, tune
from flaml.tune.searcher.suggestion import ConcurrencyLimiter
from sklearn.datasets import make_classification, make_regression

from flaml_ensemble import CaruanaAutoML, EnsembleOptions
from flaml_ensemble._capture import Fold, ValidationMetric
from flaml_ensemble._guided import (
    GuidedSearchMixin,
    _Evidence,
    _Feedback,
    _GuidedCFO,
    _plain,
    _Reference,
    _validation_errors,
)


def _data(task):
    kwargs = {"n_samples": 240, "n_features": 12, "n_informative": 6, "random_state": 17}
    if task == "regression":
        return make_regression(**kwargs)
    return make_classification(n_classes=3 if task == "multiclass" else 2, **kwargs)


@pytest.mark.parametrize(
    ("task", "metric_name", "eval_method", "objective"),
    [
        ("binary", "roc_auc", "holdout", "ensemble"),
        ("multiclass", "log_loss", "cv", "diversity"),
        ("regression", "rmse", "cv", "ensemble"),
    ],
)
def test_guided_dispatch_updates_real_cfo_with_fold_loss(
    monkeypatch, task, metric_name, eval_method, objective
):
    native_update = AutoML._update_search_state
    cfo_complete = CFO.on_trial_complete
    captures = []
    applied = []
    fold_metric = ValidationMetric(
        metric_name, None if task == "regression" else np.unique(_data(task)[1]), 3
    )

    def record_native(search, state, result, time_used):
        metric = search._state.metric
        if not captures:
            fold_metric.folds = deepcopy(metric.folds)
        captures.append((_plain(result["config"]), result["val_loss"], np.concatenate(metric.pending)))
        native_update(search, state, result, time_used)

    def record_feedback(searcher, trial_id, result=None, error=False):
        if isinstance(searcher, _GuidedCFO) and result and not trial_id.startswith("trial_for_evaluated_"):
            applied.append((len(captures), searcher, result["val_loss"]))
        cfo_complete(searcher, trial_id, result, error)

    monkeypatch.setattr(AutoML, "_update_search_state", record_native)
    monkeypatch.setattr(CFO, "on_trial_complete", record_feedback)
    settings = {
        "task": task,
        "metric": metric_name,
        "eval_method": eval_method,
        "n_splits": 3,
        "seed": 42,
        "max_iter": 15,
    }
    data = _data(task)
    native = CaruanaAutoML(portfolio="cost-three").fit(*data, **settings)
    native_configs = [config for config, _, _ in captures]
    captures.clear()
    model = CaruanaAutoML(
        portfolio="cost-three", options=EnsembleOptions(search_objective=objective, refresh_interval=3)
    ).fit(*data, **settings)
    search = model.automl_
    events = search.guidance_log
    assert model.n_trials_ == len(events) == len(captures) == 15
    assert native.start_trials_ == model.start_trials_
    assert [event["phase"] for event in events] == ["portfolio"] * 3 + ["individual"] * 6 + [objective] * 6
    assert [event["reference_epoch"] for event in events[9:]] == [1, 1, 1, 2, 2, 2]
    assert [event["reference_changed"] for event in events[9:]] == [True, False, False] * 2
    assert [config for config, _, _ in captures[:9]] == native_configs[:9]
    assert [config for config, _, _ in captures[9:]] != native_configs[9:]
    assert [trial_id for trial_id, _, _ in applied] == list(range(9, 15))
    assert len({searcher for _, searcher, _ in applied}) == 6
    assert all(loss == events[i]["objective"] for i, _, loss in applied)
    assert any(events[i]["objective"] != events[i]["standalone_loss"] for i in range(9, 15))
    assert model.single_score_ == fold_metric.natural(min(loss for _, loss, _ in captures))
    assert [event["standalone_loss"] for event in events] == [loss for _, loss, _ in captures]
    assert [event["dispatched"] for event in events] == [config for config, _, _ in captures]
    configs = {(event["learner"], json.dumps(event["dispatched"], sort_keys=True)) for event in events[:9]}
    for event in events[9:]:
        config = event["learner"], json.dumps(event["dispatched"], sort_keys=True)
        assert config not in configs
        configs.add(config)
        trial_id = event["trial_id"]
        assert all(i < trial_id for i in [*event["reference_trial_ids"], *event["seed_trial_ids"].values()])
        reference = sum(
            weight * captures[i][2]
            for i, weight in zip(event["reference_trial_ids"], event["reference_weights"])
        )
        combined = (event["reference_size"] * reference + captures[trial_id][2]) / (
            event["reference_size"] + 1
        )
        if fold_metric.classes is not None:
            reference = reference / reference.sum(axis=1, keepdims=True)
            combined = (event["reference_size"] * reference + captures[trial_id][2]) / (
                event["reference_size"] + 1
            )
            combined /= combined.sum(axis=1, keepdims=True)
        assert event["baseline_loss"] == pytest.approx(fold_metric.natural(fold_metric.score(reference)))
        assert event["combined_loss"] == pytest.approx(fold_metric.natural(fold_metric.score(combined)))
        assert event["objective"] == pytest.approx(-event["contribution"] - event["diversity_bonus"])
        if event["reference_changed"]:
            for learner, seed_id in event["seed_trial_ids"].items():
                assert events[seed_id]["learner"] == learner
                assert event["seed_objectives"][learner] != events[seed_id]["standalone_loss"]
    json.dumps([events, search.guidance_summary], allow_nan=False)
    assert not search._guidance_evidence
    assert all(searcher.observe is None for _, searcher, _ in applied)


def test_phase_budget_after_six_starts_and_early_stop(monkeypatch):
    data = _data("binary")
    options = EnsembleOptions(search_objective="ensemble")
    model = CaruanaAutoML(portfolio="cost-six", options=options).fit(*data, max_iter=11)
    search = model.automl_
    assert model.n_starts_ == 6
    assert search.guidance_summary["planned_individual_trials"] == 9
    assert search.guidance_summary["actual_directed_trials"] == 2
    tiny = CaruanaAutoML(portfolio="cost-six", options=options).fit(*data, max_iter=6).automl_
    assert tiny.guidance_summary["actual_directed_trials"] == 0
    assert tiny.guidance_summary["reason"] == "trial_budget_leaves_no_guided_capacity"
    select_estimator = AutoML._select_estimator

    def stop_after_four(search, learners):
        return select_estimator(search, learners) if search.n_trials < 4 else None

    monkeypatch.setattr(AutoML, "_select_estimator", stop_after_four)
    with pytest.warns(UserWarning, match="4 of 6 portfolio starts"):
        stopped = CaruanaAutoML(portfolio="cost-six", options=options).fit(*data, max_iter=15).automl_
    assert [event["phase"] for event in stopped.guidance_log] == ["portfolio"] * 4
    assert stopped.guidance_summary["reason"] == "search_stopped_during_warmup"


@pytest.mark.parametrize(("expire_epoch", "completed"), [(1, 9), (2, 12)])
def test_refresh_does_not_dispatch_after_search_deadline(monkeypatch, expire_epoch, completed):
    refresh_reference = GuidedSearchMixin._refresh_reference
    expired = []

    def refresh_then_expire(search, learners):
        refresh_reference(search, learners)
        if search._guidance_epoch == expire_epoch:
            search._start_time_flag -= search._state.time_budget + 1
            expired.append(search.n_trials)

    monkeypatch.setattr(GuidedSearchMixin, "_refresh_reference", refresh_then_expire)
    model = CaruanaAutoML(
        portfolio="cost-three", options=EnsembleOptions(search_objective="ensemble", refresh_interval=3)
    ).fit(*_data("binary"), max_iter=15, time_budget=30)
    assert expired == [completed]
    assert model.n_trials_ == len(model.automl_.guidance_log) == completed
    assert model.automl_.modelcount == completed
    assert model.automl_.guidance_summary["actual_directed_trials"] == completed - 9
    assert model.automl_.guidance_summary["reference_epochs"] == expire_epoch - 1


def test_local_limiter_updates_cfo_only_at_completion(monkeypatch):
    observed = []

    def observe(standalone_loss):
        observed.append(standalone_loss)
        return -0.2

    searcher = _GuidedCFO(observe=observe, metric="val_loss", mode="min", space={"steps": tune.randint(1, 8)})

    def unexpected_intermediate(trial_id, result):
        pytest.fail("FLAML forwarded an intermediate standalone loss to guided CFO")

    monkeypatch.setattr(searcher, "on_trial_result", unexpected_intermediate)
    limiter = ConcurrencyLimiter(searcher, max_concurrent=1)
    result = {"config": limiter.suggest("trial"), "val_loss": 0.1, "time_total_s": 1.0}
    limiter.on_trial_result("trial", result)
    assert not observed and searcher.metric_target == np.inf
    limiter.on_trial_complete("trial", result)
    assert observed == [0.1]
    assert searcher.metric_target == -0.2
    assert result["val_loss"] == 0.1


def test_diversity_bonus_is_bounded_and_requires_contribution():
    metric = ValidationMetric("rmse", None, 1)
    metric.folds = [Fold(np.zeros(4), np.array([1.0, 0.0, 1.0, 1.0]), None)]
    prediction = np.array([1.0, -1.0, 2.0, -2.0])
    reference = _Reference(
        prediction,
        metric.score(prediction),
        [0],
        [1.0],
        1,
        tuple(_validation_errors(metric, prediction)),
    )
    helpful = reference.evaluate(metric, -prediction, diversity_weight=100.0)
    assert helpful.error_correlation == pytest.approx(-1)
    assert helpful.contribution == pytest.approx(reference.loss)
    assert helpful.diversity_bonus == pytest.approx(0.5 * helpful.contribution)
    harmful = reference.evaluate(metric, -5 * prediction, diversity_weight=100.0)
    assert harmful.error_correlation == pytest.approx(-1)
    assert harmful.contribution < 0
    assert harmful.diversity_bonus == 0
    constant = reference.evaluate(metric, np.zeros(4), diversity_weight=100.0)
    assert constant.error_correlation is None
    assert constant.diversity_bonus == 0


def test_candidate_cap_protects_a_complement_and_keeps_native_winner():
    search = GuidedSearchMixin()
    search.max_candidates = 2
    search.pool = []
    search._guidance_evidence = {
        i: _Evidence(SimpleNamespace(loss=loss, trial_id=i), {}, 0.1)
        for i, loss in enumerate([0.3, 0.35, 0.5, 0.6])
    }
    search._guidance_scores = {
        i: _Feedback(0.3 - contribution, contribution, None, 0, -contribution)
        for i, contribution in enumerate([0, -0.02, 0.03, 0.09])
    }
    search._rank_guided_pool()
    assert [trial.trial_id for trial in search.pool] == [0, 3]
