"""Validation-guided objective epochs for the local FLAML 3.1.0 CFO path."""

from copy import deepcopy
from dataclasses import dataclass
from time import time

import numpy as np
from flaml import CFO
from flaml.automl.state import AutoMLState
from flaml.tune.searcher.suggestion import ConcurrencyLimiter

from .selection import select_ensemble

GUIDED_METRICS = frozenset({"roc_auc", "log_loss", "rmse"})


def _plain(value):
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [_plain(item) for item in value]
    return value.item() if isinstance(value, np.generic) else value


def _native_loss(metric, prediction):
    score = metric.score(prediction)
    return 1 - score if metric.maximize else score


def _unit_error(error, weight):
    if weight is not None:
        positive = weight > 0
        error, weight = error[positive], weight[positive]
    if not len(error) or error.min() == error.max():
        return None
    error = error / np.max(np.abs(error))
    error -= np.average(error, weights=weight)
    if weight is not None:
        error *= np.sqrt(weight)
    norm = np.linalg.norm(error)
    return error / norm if norm > 0 else None


def _validation_errors(metric, predictions):
    start = 0
    for fold in metric.folds:
        stop = start + len(fold.target)
        fold_predictions = predictions[start:stop]
        if metric.classes is None:
            error = fold_predictions - fold.target
        else:
            error = 1 - fold_predictions[np.arange(len(fold.target)), fold.target]
        yield _unit_error(error, fold.weight)
        start = stop


@dataclass(frozen=True)
class _Feedback:
    combined_loss: float
    contribution: float
    error_correlation: float | None
    diversity_bonus: float
    objective: float


@dataclass(frozen=True)
class _Evidence:
    trial: object
    dispatched: dict
    seconds: float


@dataclass(frozen=True)
class _Reference:
    prediction: np.ndarray
    loss: float
    trial_ids: list[int]
    weights: list[float]
    size: int
    errors: tuple

    def evaluate(self, metric, prediction, diversity_weight):
        combined = (self.size * self.prediction + prediction) / (self.size + 1)
        if metric.classes is not None:
            combined /= combined.sum(axis=1, keepdims=True)
        combined_loss = _native_loss(metric, combined)
        if not np.isfinite(combined_loss):
            return None
        contribution = float(self.loss - combined_loss)
        correlations = [
            float(np.clip(np.dot(reference_error, error), -1, 1))
            for reference_error, error in zip(self.errors, _validation_errors(metric, prediction))
            if reference_error is not None and error is not None
        ]
        correlation = sum(correlations) / len(correlations) if correlations else None
        bonus = 0.0
        if contribution > 0 and correlation is not None:
            bonus = min(0.5 * contribution, diversity_weight * (1 - correlation) / 2)
        return _Feedback(float(combined_loss), contribution, correlation, bonus, -contribution - bonus)


class _GuidedCFO(CFO):
    """Present only same-epoch losses to CFO's search threads and cache."""

    def __init__(self, *, observe, **kwargs):
        # CFO feeds evaluated_rewards through on_trial_complete during construction.
        self.observe = None
        super().__init__(**kwargs)
        self.observe = observe

    def set_search_properties(self, metric=None, mode=None, config=None, **spec):
        # AutoML sets this to its global standalone incumbent on every dispatch.
        spec.pop("metric_target", None)
        return super().set_search_properties(metric, mode, config, **spec)

    def on_trial_complete(self, trial_id, result=None, error=False):
        # FLAML 3.1.0's local ConcurrencyLimiter inherits a no-op on_trial_result.
        # Its completion callback is the first update CFO sees. Tune retains
        # standalone val_loss for SearchState.update and logging.
        if result is not None and not error and self.observe is not None:
            result = dict(result, val_loss=self.observe(result["val_loss"]))
        super().on_trial_complete(trial_id, result, error)

    def remember(self, config, objective, seconds):
        """Use CFO's own repeat filter with re-scored evidence from this epoch."""
        signature = self._ls.config_signature(config, self._ls.space)
        self._result.setdefault(
            signature, {"config": deepcopy(config), self._ls.metric: objective, "time_total_s": seconds}
        )


class GuidedSearchMixin:
    """Install the directed CFO adapter while preserving native trial capture."""

    def _search_sequential(self):
        if (
            self._hpo_method != "cfo"
            or self._learner_selector != "roundrobin"
            or self._state.metric.metric not in GUIDED_METRICS
        ):
            raise ValueError("Guidance requires round-robin CFO with roc_auc, log_loss or rmse.")
        self.guidance_log = []
        self._guidance_evidence = {}
        self._guidance_dispatch = None
        self._guidance_scores = {}
        self._guidance_reference = None
        self._guidance_epoch = 0
        self._guidance_epoch_trials = 0
        self._guidance_feedback = None
        self._guidance_requested = getattr(self, "planned", 0)
        learners = len(self.estimator_list)
        explicit = self._automl_user_configurations.get("starting_points")
        start_capacity = self._guidance_requested
        if isinstance(explicit, dict) and not start_capacity:
            start_capacity = max(
                (
                    i + 1 + (len(self._search_states[learner].init_config) - 1) * learners
                    for i, learner in enumerate(self.estimator_list)
                    if explicit.get(learner) and self._search_states[learner].init_config
                ),
                default=0,
            )
        directed = round(self._max_iter * self.ensemble_options.ensemble_fraction)
        warmup = min(self._max_iter, max(self._max_iter - directed, start_capacity + max(2, learners)))
        self._guidance_warmup = warmup
        self.guidance_summary = {
            "objective": self.ensemble_options.search_objective,
            "trial_budget": self._max_iter,
            "planned_start_capacity": start_capacity,
            "planned_individual_trials": warmup,
            "planned_directed_trials": self._max_iter - warmup,
            "evidence_limit": 2 * self.max_candidates + learners,
            "evidence_retention": "selection library, best per learner, and recent candidates",
        }
        try:
            super()._search_sequential()
        finally:
            self._finish_guidance()

    def _finish_guidance(self):
        count = len(self.guidance_log)
        directed = sum(record["reference_epoch"] is not None for record in self.guidance_log)
        reason = None
        if directed == 0:
            if self._guidance_warmup >= self._max_iter:
                reason = "trial_budget_leaves_no_guided_capacity"
            elif count < self._guidance_warmup:
                reason = "search_stopped_during_warmup"
            elif len(self._guidance_evidence) < 2:
                reason = "insufficient_valid_validation_predictions"
            else:
                reason = "search_stopped_before_guided_trial"
        self.guidance_summary.update(
            actual_individual_trials=count - directed,
            actual_directed_trials=directed,
            actual_portfolio_trials=sum(record["phase"] == "portfolio" for record in self.guidance_log),
            reference_epochs=sum(record["reference_changed"] for record in self.guidance_log),
            reason=reason,
        )
        for state in self._search_states.values():
            if state.search_alg is not None and isinstance(state.search_alg.searcher, _GuidedCFO):
                state.search_alg.searcher.observe = None
        self._guidance_evidence.clear()
        self._guidance_scores.clear()
        self._guidance_dispatch = None
        self._guidance_reference = self._guidance_feedback = None

    def _select_estimator(self, estimator_list):
        learner = super()._select_estimator(estimator_list)
        if (
            learner is not None
            and self._guidance_warmup <= self.n_trials < self._max_iter
            and len(self._guidance_evidence) >= 2
            and (
                self._guidance_reference is None
                or self._guidance_epoch_trials >= self.ensemble_options.refresh_interval
            )
            and all(
                self._search_states[name].search_alg is not None
                and not self._search_states[name].search_alg.searcher._points_to_evaluate
                for name in estimator_list
            )
        ):
            self._refresh_reference(estimator_list)
            if 0 <= self._state.time_budget <= time() - self._start_time_flag:
                return None
        return learner

    def _refresh_reference(self, learners):
        metric = self._state.metric
        matrix = np.stack([trial.predictions for trial in self.pool])
        if self.ensemble_options.accelerated:
            from ._fast import select_fast

            selected = select_fast(
                matrix, metric, iterations=self.iterations, max_candidates=self.max_candidates
            )
        else:
            selected = select_ensemble(
                matrix,
                metric.score,
                maximize=metric.maximize,
                iterations=self.iterations,
                max_candidates=self.max_candidates,
                classification=metric.classes is not None,
            )
        reference = np.zeros_like(matrix[0])
        for index, weight in zip(selected.indices, selected.weights):
            reference += weight * matrix[index]
        if metric.classes is not None:
            reference /= reference.sum(axis=1, keepdims=True)
        self._guidance_reference = _Reference(
            reference,
            _native_loss(metric, reference),
            [self.pool[i].trial_id for i in selected.indices],
            list(selected.weights),
            selected.best_size,
            tuple(_validation_errors(metric, reference)),
        )
        self._guidance_epoch += 1
        self._guidance_epoch_trials = 0
        self._guidance_scores = {
            trial_id: self._score_contribution(evidence.trial.predictions)
            for trial_id, evidence in self._guidance_evidence.items()
        }
        self._guidance_seeds = {}
        self._guidance_seed_objectives = {}
        for name in learners:
            self._reset_searcher(name)

    def _reset_searcher(self, learner):
        state = self._search_states[learner]
        previous = state.search_alg.searcher
        eligible = [
            (self._guidance_scores[trial_id].objective, trial_id, evidence)
            for trial_id, evidence in self._guidance_evidence.items()
            if evidence.trial.learner == learner
            and evidence.dispatched
            and self._guidance_scores[trial_id] is not None
        ]
        points, rewards = [], []
        if eligible:
            objective, trial_id, seed = min(eligible)
            points = [deepcopy(seed.dispatched)]
            rewards = [objective]
            self._guidance_seeds[learner] = trial_id
            self._guidance_seed_objectives[learner] = objective
        searcher = _GuidedCFO(
            observe=self._observe_guided_trial,
            metric="val_loss",
            mode="min",
            space=state.search_space,
            points_to_evaluate=points,
            evaluated_rewards=rewards,
            low_cost_partial_config=state.low_cost_partial_config,
            cat_hp_cost=state.cat_hp_cost,
            config_constraints=previous._config_constraints,
            metric_constraints=previous._metric_constraints,
            cost_attr=previous.cost_attr,
            seed=self._seed,
            allow_empty_config=True,
            num_samples=self._max_iter,
        )
        for objective, _, evidence in sorted(eligible):
            searcher.remember(evidence.dispatched, objective, evidence.seconds)
        if isinstance(previous, _GuidedCFO):
            previous.observe = None
        state.search_alg = ConcurrencyLimiter(searcher, max_concurrent=1)

    def _score_contribution(self, predictions):
        options = self.ensemble_options
        weight = options.diversity_weight if options.search_objective == "diversity" else 0.0
        return self._guidance_reference.evaluate(self._state.metric, predictions, weight)

    def _observe_guided_trial(self, standalone_loss):
        metric = self._state.metric
        if not np.isfinite(standalone_loss) or any(pred is None for pred in metric.pending):
            return np.inf
        if len(metric.pending) != metric.n_folds:
            raise RuntimeError("Guided CFO feedback requires a complete validation trial.")
        self._guidance_feedback = self._score_contribution(np.concatenate(metric.pending, axis=0))
        return np.inf if self._guidance_feedback is None else self._guidance_feedback.objective

    def _update_search_state(self, search_state, result, time_used):
        self._guidance_dispatch = deepcopy(AutoMLState.sanitize(result["config"]))
        super()._update_search_state(search_state, result, time_used)

    def _log_trial(self, search_state, estimator):
        trial_id = self.n_trials
        super()._log_trial(search_state, estimator)
        feedback = self._guidance_feedback
        self._guidance_feedback = None
        reference = self._guidance_reference
        reference_changed = reference is not None and self._guidance_epoch_trials == 0
        loss = float(search_state.val_loss) if np.isfinite(search_state.val_loss) else None
        phase = "individual"
        objective = loss
        if reference is not None:
            phase = self.ensemble_options.search_objective
            objective = feedback.objective if feedback else None
            self._guidance_epoch_trials += 1
        elif trial_id < self._guidance_requested:
            phase = "portfolio"
        self.guidance_log.append(
            {
                "trial_id": trial_id,
                "learner": estimator,
                "phase": phase,
                "dispatched": _plain(self._guidance_dispatch),
                "effective": _plain(AutoMLState.sanitize(search_state.config)),
                "standalone_loss": loss,
                "objective": objective,
                "reference_epoch": self._guidance_epoch if reference else None,
                "reference_changed": reference_changed,
                "reference_trial_ids": reference.trial_ids if reference else [],
                "reference_weights": reference.weights if reference else [],
                "reference_size": reference.size if reference else None,
                "baseline_loss": reference.loss if reference else None,
                "combined_loss": feedback.combined_loss if feedback else None,
                "contribution": feedback.contribution if feedback else None,
                "error_correlation": feedback.error_correlation if feedback else None,
                "diversity_bonus": feedback.diversity_bonus if feedback else None,
                "seed_trial_ids": self._guidance_seeds.copy() if reference_changed else {},
                "seed_objectives": self._guidance_seed_objectives.copy() if reference_changed else {},
            }
        )
        self._guidance_dispatch = None

    def _trim_pool(self):
        trial = self.pool[-1]
        seconds = self._search_states[trial.learner].trial_time
        self._guidance_evidence[trial.trial_id] = _Evidence(trial, self._guidance_dispatch, seconds)
        if self._guidance_reference is None:
            super()._trim_pool()
        else:
            self._guidance_scores[trial.trial_id] = self._guidance_feedback
            self._rank_guided_pool()
        self._limit_evidence()

    def _rank_guided_pool(self):
        ranked = sorted(
            (entry.trial for entry in self._guidance_evidence.values()),
            key=lambda trial: (trial.loss, trial.trial_id),
        )
        reserved = min(self.max_candidates - 1, max(1, self.max_candidates // 3))
        contributors = []
        for trial in ranked[1:]:
            feedback = self._guidance_scores[trial.trial_id]
            if feedback is not None and feedback.contribution > 0:
                contributors.append((feedback.objective, trial.trial_id))
        protected = {trial_id for _, trial_id in sorted(contributors)[:reserved]}
        individual_slots = self.max_candidates - len(protected)
        pool = []
        for trial in ranked:
            if trial.trial_id in protected:
                pool.append(trial)
            elif individual_slots:
                pool.append(trial)
                individual_slots -= 1
        self.pool[:] = pool

    def _limit_evidence(self):
        if len(self._guidance_evidence) <= self.guidance_summary["evidence_limit"]:
            return
        keep = {trial.trial_id for trial in self.pool}
        best_by_learner = {}
        for trial_id, evidence in self._guidance_evidence.items():
            feedback = self._guidance_scores.get(trial_id)
            priority = (feedback is None, feedback.objective if feedback else evidence.trial.loss, trial_id)
            current = best_by_learner.get(evidence.trial.learner)
            if current is None or priority < current:
                best_by_learner[evidence.trial.learner] = priority
        keep.update(priority[-1] for priority in best_by_learner.values())
        keep.update(list(self._guidance_evidence)[-self.max_candidates :])
        for trial_id in self._guidance_evidence.keys() - keep:
            del self._guidance_evidence[trial_id]
            self._guidance_scores.pop(trial_id, None)
