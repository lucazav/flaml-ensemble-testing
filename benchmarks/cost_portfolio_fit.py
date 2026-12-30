"""Time the original Caruana vote with either CFO defaults or three supplied starts."""

from copy import deepcopy
from functools import partial
from time import perf_counter
from unittest.mock import patch

from flaml import tune

from flaml_ensemble import automl
from flaml_portfolio._search import _plain, matches_start, should_stop
from flaml_portfolio.portfolio import Point

from . import timed


class _TimedSearch(automl._TrialSearch):
    def __init__(self, *, target, minimum, recent, pilot, starts, clock_start):
        super().__init__()
        self._target = target
        self._minimum = minimum
        self._recent = recent
        self._pilot = pilot
        self._starts = starts
        self._clock_start = clock_start
        self._dispatch = None
        self._start_events = []
        self._stopped_for_time = False

    def _search(self):
        # FLAML can filter starts or complete partial points during setup.
        for learner, points in self._starts.items():
            state = self._search_states[learner]
            space = {key: {"domain": domain} for key, domain in state.search_space.items()}
            point = points[0]
            if (
                points != state.init_config
                or point.keys() != space.keys()
                or not state.valid_starting_point(point, space)
            ):
                raise ValueError(f"Invalid or filtered starting point for {learner}")
        super()._search()

    def _select_estimator(self, active):
        completed = self.n_trials
        if completed != self._track_iter:
            raise RuntimeError(f"FLAML did not complete trial {completed}")
        if completed >= self._minimum:
            tail = timed.reserve("vote", self._pilot, self._recent, completed, 0.0)
            elapsed = perf_counter() - self._clock_start
            if should_stop(elapsed, completed, self._minimum, self._target, tail):
                self._stopped_for_time = True
                return None
        return super()._select_estimator(active)

    def _update_search_state(self, search_state, result, time_used):
        if self.n_trials < len(self._starts):
            # SearchState.update rewrites the dispatched number of trees.
            self._dispatch = _plain(result["config"])
        super()._update_search_state(search_state, result, time_used)

    def _log_trial(self, search_state, estimator):
        trial_id = self.n_trials
        record_start = trial_id < len(self._starts)
        if record_start:
            requested = self._starts[estimator][0]
            if (
                estimator != timed.SETTINGS["estimator_list"][trial_id]
                or self._dispatch is None
                or not matches_start(requested, self._dispatch)
            ):
                raise RuntimeError(f"Unexpected FLAML dispatch at portfolio trial {trial_id} for {estimator}")
        super()._log_trial(search_state, estimator)
        if record_start:
            # The first three trials cannot be evicted from the original 50-candidate pool.
            self._start_events.append(
                {
                    "trial_id": trial_id,
                    "learner": estimator,
                    "queue_position": 0,
                    "requested": requested,
                    "dispatched": self._dispatch,
                    "effective": _plain(search_state.config),
                    "valid": any(candidate.trial_id == trial_id for candidate in self.pool),
                }
            )
            self._dispatch = None

    def _search_sequential(self):
        super()._search_sequential()
        self._sequential_end = perf_counter()
        attempts = self._track_iter + int(not self._stopped_for_time)
        if self.n_trials != attempts:
            raise RuntimeError(f"FLAML did not complete trial {self.n_trials}")
        if len(self._start_events) != len(self._starts):
            raise RuntimeError("FLAML did not dispatch the complete starting queue")


def _start_stats(events):
    starts = [
        {
            "trial_id": event["trial_id"],
            "learner": event["learner"],
            "queue_position": event["queue_position"],
            "requested_id": Point.from_dict(event["learner"], event["requested"]).id,
            "dispatched_id": Point.from_dict(event["learner"], event["dispatched"]).id,
            "effective_id": Point.from_dict(event["learner"], event["effective"]).id,
            "valid": event["valid"],
        }
        for event in events
    ]
    return {
        "planned": len(starts),
        "dispatched": len(starts),
        "accepted": sum(event["valid"] for event in starts),
        "skipped": 0,
        "events": starts,
        "skipped_ids": [],
    }


def fit(X, y, *, metric, seed, starts, budget, history):
    """Fit one raw vote. Use the same timing policy regardless of the initial points."""
    minimum = budget.get("min_trials", 3)
    maximum = budget["max_trials"]
    if type(minimum) is not int or type(maximum) is not int or not 3 <= minimum <= maximum:
        raise ValueError("Expected trial limits with 3 <= min_trials <= max_trials")
    learners = timed.SETTINGS["estimator_list"]
    if starts and (set(starts) != set(learners) or any(len(points) != 1 for points in starts.values())):
        raise ValueError("Expected one starting point per tree family")

    target = timed.allowance(budget["seconds_per_fit"], [{"seconds": row["seconds"]} for row in history])
    recent = [
        {key: row[key] for key in ("post_seconds", "selection_seconds", "candidates")}
        for row in history[-5:]
        if row.get("candidates", 0) > 0
    ]
    options = timed.SETTINGS | {
        "estimator_list": learners.copy(),
        "task": "regression" if metric == "rmse" else "classification",
        "metric": metric,
        "max_iter": maximum,
        "seed": seed,
        "hpo_method": "cfo",
        "custom_hp": {
            learner: {
                "n_estimators": {
                    "domain": tune.lograndint(4, timed.MAX_TREES + 1),
                    "init_value": 4,
                    "low_cost_init_value": 4,
                }
            }
            for learner in learners
        },
    }
    if starts:
        options["starting_points"] = deepcopy(starts)
    model = automl.CaruanaAutoML()
    start = perf_counter()
    factory = partial(
        _TimedSearch,
        target=target,
        minimum=minimum,
        recent=recent,
        pilot=budget["pilot_seconds"],
        starts=deepcopy(starts),
        clock_start=start,
    )
    # Benchmark workers run one fit at a time. Scope the factory to that fit
    # without changing AutoML methods or the original adapter's selection.
    with patch.object(automl, "_TrialSearch", factory):
        model.fit(X, y, **options)
        finish = perf_counter()

    search = model.automl_
    trials = model.n_trials_
    if trials != search.modelcount or not minimum <= trials <= maximum:
        raise RuntimeError(f"Unexpected completed trial count {trials}")
    prefix = _start_stats(search._start_events)
    return model, {
        "target_seconds": target,
        "seconds": finish - start,
        "search_seconds": search._sequential_end - start,
        "post_seconds": finish - search._sequential_end,
        "native_refit_seconds": search.started + model.search_seconds_ - search._sequential_end,
        "selection_seconds": model.selection_seconds_,
        "extra_refit_seconds": model.refit_seconds_,
        "cost_proxy": float(timed._cost(search, "vote")),
        "trials": trials,
        "portfolio_trials": prefix["dispatched"],
        "cfo_trials": trials - prefix["dispatched"],
        "candidates": model.n_candidates_,
        "strategy": model.strategy,
        "learner": model.best_estimator,
        "config_id": Point.from_dict(model.best_estimator, search.best_config).id,
        "validation_single": model.single_score_,
        "validation_vote": model.vote_score_,
        "positions": model.selection_positions_,
        "trajectory": model.trajectory_,
        "members": [
            {key: value for key, value in member.items() if key != "config"}
            | {"config_id": Point.from_dict(member["learner"], member["config"]).id}
            for member in model.members_
        ],
        "starts": prefix,
    }
