"""A local FLAML estimator with a task-specific tree portfolio and a gated vote."""

from collections import Counter
from numbers import Real
from time import perf_counter

import numpy as np
import pandas as pd
from lightgbm.basic import LightGBMError
from sklearn.exceptions import NotFittedError

from flaml_ensemble.voting import WeightedVote

from ._search import METRICS, Budget, PortfolioSearch
from .portfolio import Portfolio
from .selection import select_greedy


def _check_data(X, y, task, metric, eval_method, n_splits, sample_weight):
    if not isinstance(X, (pd.DataFrame, np.ndarray)) or X.ndim != 2 or not X.shape[1]:
        raise ValueError("X_train must be a nonempty dense feature matrix")
    y = np.asarray(y)
    if y.shape != (len(X),) or len(X) < 2:
        raise ValueError("y_train must contain one target per row and at least two rows")
    if task not in ("classification", "regression", "binary", "multiclass"):
        raise ValueError("Only tabular classification and regression are supported")
    if eval_method not in ("holdout", "cv"):
        raise ValueError("eval_method must be holdout or cv")
    if eval_method == "cv" and (type(n_splits) is not int or not 2 <= n_splits <= len(y)):
        raise ValueError("n_splits must be between 2 and the training row count")
    if (
        pd.isna(y).any()
        or (np.issubdtype(y.dtype, np.number) and not np.isfinite(y).all())
        or (y.dtype.kind == "O" and any(isinstance(v, Real) and not np.isfinite(v) for v in y))
    ):
        raise ValueError("Targets must be finite and non-missing")
    if task == "regression":
        y = np.asarray(y, dtype=float)
        if not np.isfinite(y).all():
            raise ValueError("Targets must be finite")
        kind = task
    else:
        labels, counts = np.unique(y, return_counts=True)
        if len(labels) < 2 or counts.min() < (n_splits if eval_method == "cv" else 2):
            raise ValueError("Each class must have enough examples for disjoint validation folds")
        kind = "binary" if len(labels) == 2 else "multiclass"
        if task not in ("classification", kind):
            raise ValueError("Task disagrees with the number of classes")
    if metric not in ("auto", METRICS[kind]):
        raise ValueError(f"Expected metric {METRICS[kind]} for {kind}")
    if sample_weight is not None:
        sample_weight = np.asarray(sample_weight, dtype=float)
        if (
            sample_weight.shape != y.shape
            or not np.isfinite(sample_weight).all()
            or (sample_weight < 0).any()
            or not (sample_weight > 0).any()
        ):
            raise ValueError("Expected finite nonnegative sample weights with positive mass")
    return kind, y, sample_weight


class PortfolioAutoML:
    """Search three tree families, then deploy a vote only on a validation gain.

    The prefix counts global trials in complete round-robin cycles. Its default
    supplies one learned point per family. Use zero for ordinary CFO starts.
    Greedy iterations count positions with replacement, including the first.
    """

    def __init__(
        self, *, portfolio: Portfolio, prefix_size=3, iterations=15, max_candidates=50, max_members=3
    ):
        self.portfolio = portfolio
        self.prefix_size = prefix_size
        self.iterations = iterations
        self.max_candidates = max_candidates
        self.max_members = max_members

    def _reset(self):
        for name in tuple(vars(self)):
            if name.endswith("_") or name == "best_estimator":
                delattr(self, name)

    def fit(
        self,
        X_train,
        y_train,
        *,
        task,
        metric="auto",
        max_iter=30,
        time_budget=-1,
        seed=42,
        eval_method="holdout",
        n_splits=3,
        sample_weight=None,
        _budget=None,
    ) -> "PortfolioAutoML":
        """Fit on raw training data. Positive budgets include refits and may overrun.

        The benchmark can supply an independent timing account via _budget.
        No validation predictions or training splits are kept after selection.
        """
        started = perf_counter()
        self._reset()
        if not isinstance(self.portfolio, Portfolio):
            raise TypeError("portfolio must be a validated Portfolio")
        if type(max_iter) is not int or max_iter < 2:
            raise ValueError("max_iter must be an integer of at least two")
        for name in ("iterations", "max_candidates"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_members is not None and (
            type(self.max_members) is not int or not 1 <= self.max_members <= self.max_candidates
        ):
            raise ValueError("max_members must be None or between 1 and max_candidates")
        if (
            isinstance(time_budget, bool)
            or not isinstance(time_budget, Real)
            or not np.isfinite(time_budget)
            or (time_budget != -1 and time_budget <= 0)
        ):
            raise ValueError("time_budget must be -1 or a positive finite number of seconds")
        if _budget is not None and (time_budget != -1 or not isinstance(_budget, Budget)):
            raise ValueError("Supply either time_budget or a benchmark Budget")
        budget = Budget(float(time_budget)) if time_budget > 0 else _budget
        if budget is not None and (
            not 0 < budget.target < np.inf
            or type(budget.minimum) is not int
            or not 2 <= budget.minimum <= max_iter
        ):
            raise ValueError("Invalid benchmark budget")
        kind, y, sample_weight = _check_data(
            X_train, y_train, task, metric, eval_method, n_splits, sample_weight
        )
        starts = self.portfolio.starts(kind, self.prefix_size)
        if self.prefix_size > max_iter:
            raise ValueError("prefix_size must not exceed max_iter")
        try:
            search = PortfolioSearch().run(
                X_train,
                y,
                kind=kind,
                starts=starts,
                max_iter=max_iter,
                seed=seed,
                eval_method=eval_method,
                n_splits=n_splits,
                sample_weight=sample_weight,
                max_candidates=self.max_candidates,
                budget=budget,
                started=started,
                finalize=self._finalize,
            )
            self.automl_ = search
            self.classes_ = search.classes_ if kind != "regression" else None
            self.best_estimator = search.best_estimator
            self.metric_ = METRICS[kind]
            self.trial_log_ = search.trial_log
            self.n_trials_ = len(self.trial_log_)
            self.n_candidates_ = search.n_candidates
            self.n_starts_ = sum(row["phase"] == "portfolio" for row in self.trial_log_)
            self.skipped_starts_ = [
                p.id for p in self.portfolio.by_kind[kind][self.n_starts_ : self.prefix_size]
            ]
            total = perf_counter() - started
            self.timings_ = {
                "total_seconds": total,
                "search_seconds": search.search_seconds,
                "native_refit_seconds": search.native_refit_seconds,
                "selection_seconds": self.selection_seconds_,
                "extra_refit_seconds": self.refit_seconds_,
                "overrun_seconds": max(0.0, total - budget.target) if budget else 0.0,
            }
        except Exception:
            self._reset()
            raise
        return self

    def _finalize(self, search):
        started = perf_counter()
        metric = search._state.metric
        pool = search.pool
        selection = select_greedy(
            np.stack([c.predictions for c in pool]),
            metric.score,
            maximize=metric.maximize,
            iterations=self.iterations,
            max_members=self.max_members,
            classification=metric.classes is not None,
        )
        self.trajectory_ = [pool[i].trial_id for i in selection.trajectory]
        self.selection_positions_ = selection.best_size
        self.single_score_ = metric.natural(search.best_loss)
        self.vote_score_ = selection.score
        counts = Counter(self.trajectory_[: self.selection_positions_])

        def member(candidate, count, weight):
            return {
                "trial_id": candidate.trial_id,
                "learner": candidate.learner,
                "config": candidate.config.copy(),
                "count": count,
                "weight": weight,
                "score": metric.natural(candidate.loss),
            }

        search.vote = None
        self.chosen_strategy_ = "single"
        self.members_ = [member(pool[0], 1, 1.0)]
        improvement = (self.vote_score_ - self.single_score_) * (1 if metric.maximize else -1)
        self.selection_seconds_ = perf_counter() - started
        self.refit_seconds_ = 0.0
        if improvement <= 0 or np.isclose(self.vote_score_, self.single_score_, rtol=1e-14, atol=1e-15):
            self.fallback_reason_ = "no_validation_gain"
            return

        started = perf_counter()
        models, members = [], []
        try:
            for index, weight in zip(selection.indices, selection.weights, strict=True):
                candidate = pool[index]
                if index == 0:
                    model = search.model
                else:
                    try:
                        model, _ = search._state._train_with_config(
                            candidate.learner, candidate.config.copy(), search.data_size_full, is_retrain=True
                        )
                    except (MemoryError, ValueError, LightGBMError) as exc:
                        self.fallback_reason_ = f"refit_failed:{type(exc).__name__}"
                        return
                models.append(model)
                members.append(member(candidate, counts[candidate.trial_id], weight))
            search.vote = WeightedVote(models, selection.weights, classes=metric.classes)
            self.members_ = members
            self.chosen_strategy_ = "vote"
            self.fallback_reason_ = None
        finally:
            self.refit_seconds_ = perf_counter() - started

    def _fitted(self):
        if not hasattr(self, "automl_"):
            raise NotFittedError("Call fit before prediction")
        return self.automl_

    def predict(self, X):
        """Return predictions in the original label space."""
        search = self._fitted()
        if search.vote is None:
            return search.predict(X)
        pred = search.vote.predict(search.preprocess(X))
        return pred if self.classes_ is None else search.label_transformer.inverse_transform(pred)

    def predict_proba(self, X):
        """Return class probabilities in classes_ order."""
        search = self._fitted()
        if self.classes_ is None:
            raise ValueError("predict_proba requires a classification task")
        if search.vote is None:
            return search.predict_proba(X)
        return search.vote.predict_proba(search.preprocess(X))
