"""Time the original Caruana vote with zero, three, or six supplied starts."""

from copy import deepcopy
from functools import partial
from time import perf_counter
from unittest.mock import patch

from flaml import tune

from flaml_ensemble import automl
from flaml_ensemble.automl import _TrialSearch
from flaml_portfolio._search import _plain, matches_start
from flaml_portfolio.portfolio import Point

from . import timed
from .cost_portfolio_fit import _start_stats, _TimedSearch

MIN_TRIALS = 6


class _ExpandedTimedSearch(_TimedSearch):
    """Use the frozen time controller with a longer, audited FLAML queue."""

    def __init__(self, *, starts, **kwargs):
        super().__init__(starts=starts, **kwargs)
        self._n_starts = sum(map(len, starts.values()))

    def _search(self):
        for learner, points in self._starts.items():
            state = self._search_states[learner]
            space = {key: {"domain": domain} for key, domain in state.search_space.items()}
            if points != state.init_config or any(
                point.keys() != space.keys() or not state.valid_starting_point(point, space)
                for point in points
            ):
                raise ValueError(f"Invalid or filtered starting point for {learner}")
            if len(points) == 2 and (
                matches_start(points[0], points[1]) or matches_start(points[1], points[0])
            ):
                raise ValueError(f"Expected distinct starting points for {learner}")
        _TrialSearch._search(self)

    def _update_search_state(self, search_state, result, time_used):
        if self.n_trials < self._n_starts:
            # FLAML records the actual number of trees in place in this hook.
            self._dispatch = (_plain(result["config"]), float(time_used))
        _TrialSearch._update_search_state(self, search_state, result, time_used)

    def _log_trial(self, search_state, estimator):
        trial_id = self.n_trials
        if trial_id >= self._n_starts:
            _TrialSearch._log_trial(self, search_state, estimator)
            return

        learners = timed.SETTINGS["estimator_list"]
        position, learner_index = divmod(trial_id, len(learners))
        expected = learners[learner_index]
        requested = self._starts[expected][position]
        if estimator != expected or self._dispatch is None or not matches_start(requested, self._dispatch[0]):
            raise RuntimeError(f"Unexpected FLAML dispatch at portfolio trial {trial_id} for {estimator}")

        _TrialSearch._log_trial(self, search_state, estimator)
        dispatched, seconds = self._dispatch
        self._start_events.append(
            {
                "trial_id": trial_id,
                "learner": estimator,
                "queue_position": position,
                "requested": requested,
                "dispatched": dispatched,
                "effective": _plain(search_state.config),
                "seconds": seconds,
                "valid": any(candidate.trial_id == trial_id for candidate in self.pool),
            }
        )
        self._dispatch = None
        if self.n_trials == self._n_starts and any(
            self._search_states[learner].search_alg.searcher._points_to_evaluate for learner in learners
        ):
            raise RuntimeError("FLAML did not consume the complete starting queue")

    def _search_sequential(self):
        _TrialSearch._search_sequential(self)
        self._sequential_end = perf_counter()
        attempts = self._track_iter + int(not self._stopped_for_time)
        if self.n_trials != attempts:
            raise RuntimeError(f"FLAML did not complete trial {self.n_trials}")
        if len(self._start_events) != self._n_starts:
            raise RuntimeError("FLAML did not dispatch the complete starting queue")


def fit(X, y, *, metric, seed, starts, budget, history):
    """Fit one raw vote under the shared time policy and six-trial minimum."""
    minimum = budget.get("min_trials", MIN_TRIALS)
    maximum = budget["max_trials"]
    if type(minimum) is not int or type(maximum) is not int or minimum != MIN_TRIALS or minimum > maximum:
        raise ValueError(f"Expected trial limits with min_trials = {MIN_TRIALS} <= max_trials")
    learners = timed.SETTINGS["estimator_list"]
    if not isinstance(starts, dict) or (
        starts
        and (
            starts.keys() != set(learners)
            or any(
                not isinstance(points, list) or not all(isinstance(point, dict) for point in points)
                for points in starts.values()
            )
            or {len(points) for points in starts.values()} not in ({1}, {2})
        )
    ):
        raise ValueError("Expected no starting points or one or two points per tree family")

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
        _ExpandedTimedSearch,
        target=target,
        minimum=minimum,
        recent=recent,
        pilot=budget["pilot_seconds"],
        starts=deepcopy(starts),
        clock_start=start,
    )
    # Benchmark workers run one sequential fit at a time.
    with patch.object(automl, "_TrialSearch", factory):
        model.fit(X, y, **options)
        finish = perf_counter()

    search = model.automl_
    trials = model.n_trials_
    if trials != search.modelcount or not minimum <= trials <= maximum:
        raise RuntimeError(f"Unexpected completed trial count {trials}")
    prefix = _start_stats(search._start_events)
    for stats, event in zip(prefix["events"], search._start_events, strict=True):
        stats.update({key: event[key] for key in ("requested", "dispatched", "effective", "seconds")})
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
