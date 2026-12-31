"""FLAML 3.1.0 adapter for a shared search, single winner and weighted vote."""

from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter
from warnings import warn

import flaml
import numpy as np
from flaml import AutoML
from flaml.automl.state import AutoMLState
from sklearn.exceptions import NotFittedError

from ._capture import ValidationMetric
from ._pipeline import select_vote
from ._starts import LEARNERS, matches_start, starting_points
from .options import EnsembleOptions
from .voting import WeightedVote


@dataclass
class _Trial:
    trial_id: int
    learner: str
    config: dict
    loss: float
    predictions: np.ndarray
    profile: dict | None = None


class _TrialSearch(AutoML):
    """The private FLAML hooks used here are specific to version 3.1.0."""

    ensemble_options = EnsembleOptions()
    selection_seed = 42

    def _log_trial(self, search_state, estimator):
        # log_type='all' calls this after SearchState.update has recorded the
        # effective iteration count, including for non-winning configurations.
        super()._log_trial(search_state, estimator)
        trial_id = self.n_trials
        self.n_trials += 1
        loss = search_state.val_loss
        predictions = self._state.metric.finish_trial(np.isfinite(loss))
        profile = (
            self._state.metric.finish_profile(search_state.trial_time)
            if self.ensemble_options.cost_policy
            else None
        )
        if predictions is None:
            return
        config = deepcopy(AutoMLState.sanitize(search_state.config))
        self.pool.append(_Trial(trial_id, estimator, config, float(loss), predictions, profile))
        self._trim_pool()

    def _trim_pool(self):
        self.pool.sort(key=lambda t: (t.loss, t.trial_id))
        del self.pool[self.max_candidates :]

    def _search(self):
        # Finish selection while FLAML still owns the data needed by its refit
        # routine. AutoML.fit releases its training partitions on return.
        self.pool = []
        self.n_trials = 0
        super()._search()
        self.search_seconds = perf_counter() - self.started
        metric = self._state.metric
        if not self.pool or self.model is None:
            raise RuntimeError("FLAML did not complete a valid trial and refit. Increase the search budget.")
        winner = self.pool[0]
        if winner.learner != self.best_estimator or winner.loss != self.best_loss:
            raise RuntimeError("Candidate library disagrees with FLAML's best trial.")
        started = perf_counter()
        self.selection, self.gate, self.diagnostics = select_vote(
            self.pool,
            metric,
            options=self.ensemble_options,
            iterations=self.iterations,
            cap=self.max_candidates,
            seed=self.selection_seed,
            training_x=self._state.X_train if self.ensemble_options.conditional else None,
        )
        if self.ensemble_options.search_objective != "individual":
            self.diagnostics["guidance"] = self.guidance_log
            self.diagnostics["search"] = self.guidance_summary
        self.selection_seconds = perf_counter() - started
        self.trajectory = [self.pool[i].trial_id for i in self.selection.trajectory]
        self.members = []
        models = []
        # Preserve the trial IDs for auditing while sharing full-data refits
        # across trials whose effective hyperparameters coincide.
        refits = [(winner, self.model)]
        started = perf_counter()
        for i, weight in zip(self.selection.indices, self.selection.weights):
            trial = self.pool[i]
            for previous, fitted in refits:
                if previous.learner == trial.learner and previous.config == trial.config:
                    break
            else:
                fitted, _ = self._state._train_with_config(
                    trial.learner, trial.config, self.data_size_full, is_retrain=True
                )
                refits.append((trial, fitted))
            models.append(fitted)
            self.members.append(
                {
                    "trial_id": trial.trial_id,
                    "learner": trial.learner,
                    "config": {
                        k: v.item() if isinstance(v, np.generic) else v for k, v in trial.config.items()
                    },
                    "score": metric.natural(trial.loss),
                    "weight": float(weight),
                    "count": self.trajectory[: self.selection.best_size].count(trial.trial_id),
                }
            )
        self.vote = WeightedVote(models, self.selection.weights, classes=metric.classes)
        if self.gate is not None:
            from ._conditional import ConditionalVote

            self.vote = ConditionalVote(self.vote, self.gate)
        self.refit_seconds = perf_counter() - started
        self.n_candidates = len(self.pool)
        self.pool.clear()
        metric.folds.clear()
        metric.features.clear()
        self._state.metric = metric.metric


def _plain_config(config):
    return {k: v.item() if isinstance(v, np.generic) else v for k, v in AutoMLState.sanitize(config).items()}


class _WarmStartSearch(_TrialSearch):
    """Check FLAML's native queues and record each completed portfolio trial."""

    def _search(self):
        # FLAML can silently drop points outside a data-dependent search space.
        # Check the resolved domains before the first learner is fitted.
        for learner, points in self.starts.items():
            state = self._search_states[learner]
            for point in points:
                for name, value in point.items():
                    if not state.valid_starting_point_one_dim(value, state.search_space.get(name)):
                        raise ValueError(
                            f"Portfolio start for {learner} uses {name}={value!r} outside the search space "
                            "for these data and custom_hp. Use portfolio=None or adjust the search space."
                        )
            if state.init_config != points:
                raise RuntimeError(f"FLAML changed the starting points for {learner}.")
        self.start_trials = []
        self.planned = sum(map(len, self.starts.values()))
        super()._search()
        if len(self.start_trials) < self.planned:
            warn(
                f"Search stopped after {len(self.start_trials)} of {self.planned} portfolio starts. "
                "Only completed trials were available for selection.",
                stacklevel=3,
            )

    def _update_search_state(self, search_state, result, time_used):
        trial_id = self.n_trials
        if trial_id >= self.planned:
            return super()._update_search_state(search_state, result, time_used)
        round_id, index = divmod(trial_id, len(LEARNERS))
        learner = LEARNERS[index]
        requested = self.starts[learner][round_id]
        # SearchState.update can replace the requested tree count with the fitted one.
        dispatched = _plain_config(result["config"])
        if search_state is not self._search_states[learner] or not matches_start(requested, dispatched):
            raise RuntimeError(f"Unexpected portfolio configuration at trial {trial_id} for {learner}.")
        super()._update_search_state(search_state, result, time_used)
        self.start_trials.append(
            {
                "trial_id": trial_id,
                "learner": learner,
                "requested": requested,
                "dispatched": dispatched,
                "effective": _plain_config(search_state.config),
            }
        )


class CaruanaAutoML:
    """Search once with FLAML and fit a weighted soft vote on the selected trials.

    strategy='vote' returns the raw Azure-style vote. 'auto' selects voting only
    for a strictly better validation score. 'single' uses FLAML's winner.
    Each prediction call can override the strategy without refitting.

    portfolio=None keeps FLAML's standard initialization. 'cost-three' and
    'cost-six' spend the first three or six trials on task-specific starts
    before CFO proposes further configurations in the same search.
    Pass EnsembleOptions to try an opt-in change to learning or inference.
    diagnostics_ describes the fitted stages in candidate_trial_ids order.
    trajectory_ and count always refer to the unmodified greedy path.
    """

    def __init__(self, *, strategy="vote", iterations=None, max_candidates=50, portfolio=None, options=None):
        self.strategy = strategy
        self.iterations = iterations
        self.max_candidates = max_candidates
        self.portfolio = portfolio
        self.options = options

    def fit(
        self,
        X_train,
        y_train,
        *,
        task="classification",
        metric="auto",
        eval_method="holdout",
        max_iter=15,
        time_budget=-1,
        n_splits=5,
        estimator_list=None,
        **settings,
    ):
        """Fit one local search. All selection uses inner validation predictions.

        The default trial limit is 15. A positive time_budget limits search,
        not post-search selection or final refits. See README for supported
        FLAML options. Use an untouched outer test partition for evaluation.
        """
        if flaml.__version__ != "3.1.0":
            raise RuntimeError("This adapter requires FLAML 3.1.0.")
        if self.strategy not in ("vote", "single", "auto"):
            raise ValueError("strategy must be vote, single or auto")
        if type(max_iter) is not int or max_iter < 2:
            raise ValueError("max_iter must be at least 2. FLAML skips validation for max_iter=1.")
        iterations = min(15, max_iter) if self.iterations is None else self.iterations
        if type(iterations) is not int or not 1 <= iterations <= max_iter:
            raise ValueError("iterations must be between 1 and max_iter")
        if type(self.max_candidates) is not int or self.max_candidates < 1:
            raise ValueError("max_candidates must be a positive integer")
        if task not in ("classification", "regression", "binary", "multiclass"):
            raise ValueError("Only tabular classification and regression are supported")
        if eval_method not in ("holdout", "cv"):
            raise ValueError("eval_method must be holdout or cv")
        if np.ndim(y_train) != 1:
            raise ValueError("y_train must be one dimensional")
        if eval_method == "cv" and (type(n_splits) is not int or not 2 <= n_splits <= len(y_train)):
            raise ValueError("n_splits must be between 2 and the training row count")
        if "sample_weight" in settings:
            weights = np.asarray(settings["sample_weight"], dtype=float)
            if (
                weights.shape != (len(y_train),)
                or not np.isfinite(weights).all()
                or (weights < 0).any()
                or not (weights > 0).any()
            ):
                raise ValueError(
                    "sample_weight requires one finite nonnegative weight per row and positive mass"
                )
            settings["sample_weight"] = weights
        if task != "regression":
            values, counts = np.unique(y_train, return_counts=True)
            classes = np.arange(len(values))
            if len(values) < 2 or counts.min() < (n_splits if eval_method == "cv" else 2):
                raise ValueError("Each class must have enough examples for disjoint validation folds.")
            if (task == "binary" and len(values) != 2) or (task == "multiclass" and len(values) <= 2):
                raise ValueError("The specified task does not match the number of classes.")
            allowed = {"log_loss", "accuracy", "macro_f1", "micro_f1"}
            if len(values) == 2:
                allowed.update(("roc_auc", "ap"))
            if metric == "auto":
                metric = "roc_auc" if len(values) == 2 else "log_loss"
        else:
            classes = None
            allowed = {"rmse", "mse", "mae", "r2"}
            if metric == "auto":
                metric = "r2"
        if metric not in allowed:
            raise ValueError(f"Unsupported metric for this task. Choose from {sorted(allowed)}")
        fixed = {
            "sample": False,
            "auto_augment": False,
            "allow_label_overlap": False,
            "retrain_full": True,
            "log_type": "all",
            "ensemble": False,
            "mlflow_logging": False,
            "use_ray": False,
            "use_spark": False,
            "n_concurrent_trials": 1,
            "featurization": "off",
        }
        for key, value in fixed.items():
            if key in settings and settings[key] != value:
                raise ValueError(f"The shared trial library requires {key}={value!r}")
        supported = {
            "seed",
            "n_jobs",
            "split_ratio",
            "learner_selector",
            "verbose",
            "sample_weight",
            "log_file_name",
            "starting_points",
            "custom_hp",
            "hpo_method",
            "early_stop",
        }
        unsupported = settings.keys() - fixed.keys() - supported
        if unsupported:
            raise ValueError(f"Unsupported FLAML settings: {sorted(unsupported)}")
        options = {"n_jobs": 1, "seed": 42, "verbose": 0, "learner_selector": "roundrobin"}
        options.update(fixed)
        options.update(settings)
        if estimator_list is None:
            estimator_list = list(LEARNERS)
        choices = self.options if self.options is not None else EnsembleOptions()
        if not isinstance(choices, EnsembleOptions):
            raise TypeError("options must be an EnsembleOptions instance or None")
        choices.check_fit(metric, options, self.strategy)
        scorer = ValidationMetric(
            metric,
            classes,
            n_splits if eval_method == "cv" else 1,
            profile=choices.cost_policy is not None,
            capture_features=choices.conditional,
        )
        standard, warm = _TrialSearch, _WarmStartSearch
        if choices.search_objective != "individual":
            from ._directed import DirectedSearch, DirectedWarmStartSearch

            standard, warm = DirectedSearch, DirectedWarmStartSearch
            options["hpo_method"] = "cfo"
        if self.portfolio is None:
            search = standard()
        else:
            kind = "regression" if classes is None else "binary" if len(classes) == 2 else "multiclass"
            search = warm()
            search.starts = starting_points(self.portfolio, kind, max_iter, estimator_list, options)
            estimator_list = list(LEARNERS)
            options["starting_points"] = deepcopy(search.starts)
            options["hpo_method"] = "cfo"
        search.ensemble_options = choices
        search.selection_seed = options["seed"]
        search.max_candidates = self.max_candidates
        search.iterations = iterations
        search.started = perf_counter()
        search.fit(
            X_train,
            y_train,
            task=task,
            metric=scorer,
            eval_method=eval_method,
            max_iter=max_iter,
            time_budget=time_budget,
            n_splits=n_splits,
            estimator_list=estimator_list,
            **options,
        )
        # FLAML 3.1.0 drops the partitions on return but can retain both
        # row-weight arrays. Neither is needed by these fitted predictors.
        for key in ("weight_val", "sample_weight_all"):
            vars(search._state).pop(key, None)
        self.automl_ = search
        self.options_ = choices
        self.last_early_exit_ = None
        self.diagnostics_ = search.diagnostics
        self.best_estimator = search.best_estimator
        self.metric_ = metric
        self.single_score_ = scorer.natural(search.best_loss)
        self.vote_score_ = float(search.selection.score)
        improved = (
            self.vote_score_ > self.single_score_
            if scorer.maximize
            else self.vote_score_ < self.single_score_
        )
        # A vote made only of the winner can look better by a few ULPs
        # after averaging. Keep the native predictor on numerical ties.
        tied = np.isclose(self.vote_score_, self.single_score_, rtol=1e-14, atol=1e-15)
        self.chosen_strategy_ = "vote" if improved and not tied else "single"
        self.members_ = search.members
        self.selection_positions_ = search.selection.best_size
        self.trajectory_ = search.trajectory
        self.n_trials_ = search.n_trials
        self.start_trials_ = search.start_trials if self.portfolio is not None else []
        self.n_starts_ = len(self.start_trials_)
        self.n_candidates_ = search.n_candidates
        self.search_seconds_ = search.search_seconds
        self.selection_seconds_ = search.selection_seconds
        self.refit_seconds_ = search.refit_seconds
        self.classes_ = search.classes_ if classes is not None else None
        return self

    def _use_vote(self, strategy):
        if not hasattr(self, "automl_"):
            raise NotFittedError("Call fit before prediction.")
        strategy = self.strategy if strategy is None else strategy
        if strategy == "auto":
            strategy = self.chosen_strategy_
        if strategy not in ("single", "vote"):
            raise ValueError("strategy must be vote, single or auto")
        return strategy == "vote"

    def predict(self, X, *, strategy=None):
        """Predict in the original label space using raw input features."""
        if not self._use_vote(strategy):
            return self.automl_.predict(X)
        transformed = self.automl_.preprocess(X)
        if self.classes_ is not None and getattr(getattr(self, "options_", None), "early_exit", False):
            from ._early import predict_early

            pred, self.last_early_exit_ = predict_early(self.automl_.vote, transformed)
        else:
            pred = self.automl_.vote.predict(transformed)
        if self.classes_ is None:
            return pred
        return self.automl_.label_transformer.inverse_transform(pred)

    def predict_weights(self, X):
        """Return one row of mixture weights per input in members_ order.

        This describes the vote even if strategy='single' is selected.
        """
        self._use_vote("vote")
        vote = self.automl_.vote
        if hasattr(vote, "row_weights"):
            return vote.row_weights(self.automl_.preprocess(X))
        rows = X.shape[0] if hasattr(X, "shape") else len(X)
        return np.broadcast_to(vote.weights, (rows, len(vote.weights))).copy()

    def predict_proba(self, X, *, strategy=None):
        """Return probabilities in classes_ order."""
        vote = self._use_vote(strategy)
        if self.classes_ is None:
            raise ValueError("predict_proba requires a classification task")
        if not vote:
            return self.automl_.predict_proba(X)
        return self.automl_.vote.predict_proba(self.automl_.preprocess(X))
