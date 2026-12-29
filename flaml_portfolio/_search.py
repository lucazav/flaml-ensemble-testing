"""Private, sequential FLAML 3.1.0 hooks for warm starts and held-out predictions."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from math import isclose
from time import perf_counter

import flaml
import numpy as np
from flaml import AutoML, tune
from flaml.automl.state import AutoMLState

from flaml_ensemble._capture import ValidationMetric

FAMILIES = ("rf", "extra_tree", "lgbm")
METRICS = {"binary": "roc_auc", "multiclass": "log_loss", "regression": "rmse"}


@dataclass(frozen=True)
class Budget:
    """A soft fit budget. The external reserve, if supplied, sees only a trial count."""

    target: float
    minimum: int = 2
    reserve: Callable[[int], float] | None = None


def should_stop(elapsed: float, completed: int, minimum: int, target: float, reserve: float) -> bool:
    return completed >= minimum and elapsed + 0.5 * elapsed / completed + reserve >= target


@dataclass
class Candidate:
    trial_id: int
    learner: str
    config: dict
    loss: float
    predictions: np.ndarray


def retain(pool: list[Candidate], candidate: Candidate, limit: int):
    """Deduplicate by exact effective parameters, keeping the earliest minimum."""
    for i, current in enumerate(pool):
        if current.learner == candidate.learner and current.config == candidate.config:
            if current.loss <= candidate.loss:
                return
            del pool[i]
            break
    pool.append(candidate)
    pool.sort(key=lambda t: (t.loss, t.trial_id))
    del pool[limit:]


def matches_start(requested: dict, dispatched: dict) -> bool:
    """Allow roundoff in CFO's continuous transformations, only for dispatch checks."""
    return requested.keys() == dispatched.keys() and all(
        isclose(value, dispatched[name], rel_tol=1e-12, abs_tol=1e-15)
        if isinstance(value, float)
        else type(value) is type(dispatched[name]) and value == dispatched[name]
        for name, value in requested.items()
    )


def _plain(config):
    return {k: v.item() if isinstance(v, np.generic) else v for k, v in AutoMLState.sanitize(config).items()}


class PortfolioSearch(AutoML):
    """One native search. Finalization runs while FLAML still owns the training split."""

    def run(
        self,
        X,
        y,
        *,
        kind,
        starts,
        max_iter,
        seed,
        eval_method="holdout",
        n_splits=3,
        sample_weight=None,
        max_candidates=50,
        budget=None,
        started=None,
        finalize=None,
    ):
        if flaml.__version__ != "3.1.0":
            raise RuntimeError("PortfolioSearch requires FLAML 3.1.0")
        self.started = perf_counter() if started is None else started
        self.budget = budget
        self.finalize = finalize
        self.trial_log = []
        self.max_candidates = max_candidates
        self.pool = []
        self.starts = deepcopy(starts)
        self.n_starts = sum(map(len, self.starts.values()))
        self.stopped_for_time = False
        self._dispatch = None
        if starts and (set(starts) != set(FAMILIES) or len({len(v) for v in starts.values()}) != 1):
            raise ValueError("Expected balanced starting point queues")
        if max_iter < max(2, self.n_starts):
            raise ValueError("Too few trials for requested starting points")
        classes = None if kind == "regression" else np.arange(len(np.unique(y)))
        scorer = ValidationMetric(METRICS[kind], classes, n_splits if eval_method == "cv" else 1)
        options = {}
        if starts:
            options["starting_points"] = deepcopy(starts)
        if sample_weight is not None:
            options["sample_weight"] = sample_weight
        try:
            self.fit(
                X,
                y,
                task="regression" if kind == "regression" else "classification",
                metric=scorer,
                max_iter=max_iter,
                time_budget=-1,
                seed=seed,
                n_jobs=1,
                n_concurrent_trials=1,
                use_ray=False,
                use_spark=False,
                mlflow_logging=False,
                ensemble=False,
                sample=False,
                auto_augment=False,
                allow_label_overlap=False,
                featurization="off",
                eval_method=eval_method,
                split_ratio=0.2,
                n_splits=n_splits,
                learner_selector="roundrobin",
                hpo_method="cfo",
                estimator_list=list(FAMILIES),
                retrain_full=True,
                early_stop=False,
                log_type="all",
                verbose=0,
                custom_hp={
                    family: {
                        "n_estimators": {
                            "domain": tune.lograndint(4, 129),
                            "init_value": 4,
                            "low_cost_init_value": 4,
                        }
                    }
                    for family in FAMILIES
                },
                **options,
            )
        finally:
            self.pool.clear()
            scorer.folds.clear()
            scorer.pending.clear()
            self.budget = self.finalize = self._dispatch = None
            self._state.metric = scorer.metric
            if hasattr(self, "_automl_user_configurations"):
                self._automl_user_configurations["metric"] = scorer.metric
            # FLAML omits its standard cleanup when a hook raises.
            for obj, names in (
                (self, ("_X_train_all", "_y_train_all", "_sample_weight_full")),
                (
                    self._state,
                    (
                        "X_train",
                        "X_train_all",
                        "X_val",
                        "y_train",
                        "y_train_all",
                        "y_val",
                        "weight_val",
                        "sample_weight_all",
                        "kf",
                        "fit_kwargs",
                        "fit_kwargs_by_estimator",
                        "groups",
                        "groups_all",
                        "groups_val",
                    ),
                ),
            ):
                for name in names:
                    vars(obj).pop(name, None)
        return self

    def _select_estimator(self, estimator_list):
        policy = self.budget
        count = len(self.trial_log)
        if policy and count >= policy.minimum:
            elapsed = perf_counter() - self.started
            tail = policy.reserve(count) if policy.reserve else 2 * elapsed / count
            if should_stop(elapsed, count, policy.minimum, policy.target, tail):
                self.stopped_for_time = True
                return None
        return super()._select_estimator(estimator_list)

    def _update_search_state(self, search_state, result, time_used):
        # SearchState.update rewrites tree counts and drops the trained estimator.
        if self._dispatch is not None or not result:
            raise RuntimeError("Unexpected FLAML dispatch order")
        self._dispatch = (_plain(deepcopy(result["config"])), float(time_used))
        super()._update_search_state(search_state, result, time_used)

    def _log_trial(self, search_state, estimator):
        super()._log_trial(search_state, estimator)
        if self._dispatch is None:
            raise RuntimeError("Missing FLAML dispatch")
        dispatched, seconds = self._dispatch
        self._dispatch = None
        i = len(self.trial_log)
        position = None
        requested = None
        if i < self.n_starts:
            position, family_index = divmod(i, len(FAMILIES))
            requested = self.starts[estimator][position]
            if estimator != FAMILIES[family_index] or not matches_start(requested, dispatched):
                raise RuntimeError(f"Unexpected FLAML dispatch at portfolio position {i} for {estimator}")
        effective = _plain(search_state.config)
        loss = float(search_state.val_loss)
        pred = self._state.metric.finish_trial(np.isfinite(loss))
        self.trial_log.append(
            {
                "trial_id": i,
                "learner": estimator,
                "phase": "portfolio" if requested else "cfo",
                "queue_position": position,
                "requested": requested,
                "dispatched": dispatched,
                "effective": effective,
                "loss": loss if pred is not None else None,
                "seconds": seconds,
                "valid": pred is not None,
            }
        )
        if pred is not None:
            retain(self.pool, Candidate(i, estimator, effective, loss, pred), self.max_candidates)

    def _search_sequential(self):
        super()._search_sequential()
        self.search_seconds = perf_counter() - self.started

    def _search(self):
        for name, points in self.starts.items():
            state = self._search_states[name]
            space = {key: {"domain": domain} for key, domain in state.search_space.items()}
            if points != state.init_config or any(
                point.keys() != space.keys() or not state.valid_starting_point(point, space)
                for point in points
            ):
                raise ValueError(f"Invalid or filtered starting point for {name}")
        super()._search()
        self.native_refit_seconds = perf_counter() - self.started - self.search_seconds
        if self._dispatch or self.modelcount != len(self.trial_log):
            raise RuntimeError("FLAML trial capture incomplete")
        if not self.stopped_for_time and len(self.trial_log) < self.n_starts:
            raise RuntimeError("FLAML did not dispatch the complete starting queue")
        if not self.pool or self.model is None:
            raise RuntimeError("No valid FLAML winner")
        winner = self.pool[0]
        if (winner.learner, winner.loss, winner.config) != (
            self.best_estimator,
            self.best_loss,
            _plain(self.best_config),
        ):
            raise RuntimeError("Trial pool disagrees with FLAML winner")
        self.n_candidates = len(self.pool)
        if self.finalize is not None:
            self.finalize(self)
