"""Training-only pilot for the sequential FLAML benchmark procedures.

Run in an isolated process. The existing benchmark adapters temporarily
patch FLAML during fit. No evaluation data or historical scores are loaded.
"""

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold
from threadpoolctl import threadpool_limits

from flaml_portfolio import load_portfolio
from flaml_portfolio._search import METRICS
from flaml_portfolio.automl import _check_data

from . import expanded_portfolio_fit, portfolio_run, timed
from .portfolio_report import TASK_SPREAD, _delta

PORTFOLIOS = Path(__file__).with_name("portfolio")
STARTS = {"three": ("cost-v1", 3), "six": ("cost-six", 6), "v1": ("v1", 3)}
PRIORITY = ("single", "cfo", "three", "six", "v1", "stack")


def _data(X, y, task):
    if isinstance(X, pd.DataFrame) and isinstance(y, pd.Series) and not X.index.equals(y.index):
        raise ValueError("Check the training frame and target index before splitting")
    kind, y, _ = _check_data(X, y, task, "auto", "holdout", 3, None)
    if kind == "regression" and np.ptp(y) == 0:
        raise ValueError("Cannot compare methods on a constant target")
    return pd.DataFrame(X).reset_index(drop=True), y, kind


def profile_training(X, y, *, task):
    """Describe the training sample and suggest a shortlist without fitting."""
    return _profile(*_data(X, y, task))


def _profile(X, y, kind):
    counts = None if kind == "regression" else np.unique(y, return_counts=True)[1]
    methods = ["single", "cfo", "three"]
    if kind == "regression":
        methods.append("six")
    elif kind == "multiclass":
        methods.append("stack")
    return {
        "kind": kind,
        "metric": METRICS[kind],
        "rows": len(X),
        "features": X.shape[1],
        "classes": None if counts is None else len(counts),
        "min_class_count": None if counts is None else int(counts.min()),
        "duplicate_rows": int(X.duplicated(keep=False).sum()),
        "rows_with_missing": int(X.isna().any(axis=1).sum()),
        "target_copies": tuple(
            name for name, col in X.items() if not col.hasnans and np.array_equal(col.to_numpy(), y)
        ),
        "preferred_vote": "six" if kind == "regression" else "three",
        "methods": tuple(methods),
    }


def _partitions(X, y, kind, n_splits):
    classification = kind != "regression"
    if classification and np.unique(y, return_counts=True)[1].min() < n_splits:
        raise ValueError("Too few rows per class for the requested number of folds")
    splitter = StratifiedKFold if classification else KFold
    folds = list(splitter(n_splits, shuffle=True, random_state=701).split(X, y))
    for train, _ in folds:
        if classification and np.unique(y[train], return_counts=True)[1].min() < 5:
            raise ValueError("Keep at least five rows per class in each fit for the inner 20% holdout")
        if not classification and np.ptp(y[train]) == 0:
            raise ValueError("At least one pilot training fold has a constant target")
    return folds


def _recommend(runs, metric, seconds_per_fit, max_predict_ms):
    summary = runs.groupby("method").agg(
        score=("score", "mean"),
        fit_mean_s=("fit_s", "mean"),
        fit_max_s=("fit_s", "max"),
        predict_max_ms=("predict_ms", "max"),
    )
    summary = summary.loc[[m for m in PRIORITY if m in summary.index]]
    summary["eligible"] = True
    if seconds_per_fit is not None:
        summary["eligible"] &= summary.fit_mean_s <= seconds_per_fit * (1 + TASK_SPREAD)
    if max_predict_ms is not None:
        summary["eligible"] &= summary.predict_max_ms <= max_predict_ms
    eligible = summary.index[summary.eligible].tolist()
    if not eligible:
        return None, summary

    def wins(candidate, reference):
        return _delta(metric, candidate, reference)["practical_sign"] == 1

    # Compare every challenger against the same feasible baseline.
    reference = eligible[0]
    scores = summary.score
    by_seed = runs.groupby(["method", "seed"]).score.mean().unstack()
    summary["winning_seeds"] = [
        sum(wins(a, b) for a, b in zip(by_seed.loc[m], by_seed.loc[reference], strict=True))
        for m in summary.index
    ]
    better = [
        m
        for m in eligible
        if wins(scores[m], scores[reference]) and summary.loc[m, "winning_seeds"] > len(by_seed.columns) / 2
    ]
    if not better:
        return reference, summary
    best = (max if metric == "roc_auc" else min)(scores[m] for m in better)
    return next(m for m in better if not wins(best, scores[m])), summary


def _fit(X, y, kind, method, seed, budget, history):
    metric = METRICS[kind]
    if method in ("single", "stack"):
        model, stats = portfolio_run._fit_model(X, y, metric, method, seed, budget, history, None)
    else:
        starts = {}
        if method in STARTS:
            name, size = STARTS[method]
            starts = load_portfolio(PORTFOLIOS / f"{name}.json").starts(kind, size)
        model, stats = expanded_portfolio_fit.fit(
            X, y, metric=metric, seed=seed, starts=starts, budget=budget, history=history
        )
        if stats["starts"]["accepted"] != stats["portfolio_trials"]:
            raise RuntimeError(f"Invalid warm start in {method}")
    if isfinite(budget["seconds_per_fit"]):
        history.append({key: stats.get(key, 0) for key in portfolio_run.TIMING_FIELDS})
    elif stats["trials"] != budget["max_trials"]:
        raise RuntimeError(f"Incomplete fixed-trial search for {method}")
    return model, stats


def _measure(model, X, y, metric, batch_size):
    predict = model.predict if metric == "rmse" else model.predict_proba
    score = portfolio_run._score_predictions(
        np.asarray(predict(X)), y, metric, getattr(model, "classes_", None)
    )
    if not isfinite(score):
        raise ValueError("Non-finite pilot score")
    batch = X.iloc[:batch_size]
    times = []
    for _ in range(3):
        start = perf_counter()
        predict(batch)
        times.append(1000 * (perf_counter() - start))
    return score, median(times)


@dataclass
class PilotResult:
    """Training-fold evidence and a provisional recommendation."""

    choice: str | None
    summary: pd.DataFrame
    runs: pd.DataFrame
    _kind: str
    _budget: dict
    _history: dict

    def with_latency_limit(self, max_predict_ms):
        """Repeat the decision on the same recorded batches. None removes the limit."""
        _check_limit(max_predict_ms)
        return _result(self.runs, self._kind, self._budget, self._history, max_predict_ms)

    def refit(self, X, y):
        """Refit the chosen procedure on the training data using the first seed."""
        if self.choice is None:
            raise ValueError("No eligible method to refit")
        X, y, kind = _data(X, y, self._kind)
        # Reuse timing estimates without carrying the pilot's timing debt forward.
        recent = [
            row | {"seconds": self._budget["seconds_per_fit"]} for row in self._history[self.choice][-5:]
        ]
        with threadpool_limits(1):
            model, _ = _fit(X, y, kind, self.choice, int(self.runs.seed.iloc[0]), self._budget, recent)
        return model


def _check_limit(value):
    if value is not None and (
        isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value <= 0
    ):
        raise ValueError("Time limits must be finite and positive")


def _result(runs, kind, budget, history, max_predict_ms):
    target = budget["seconds_per_fit"]
    choice, summary = _recommend(runs, METRICS[kind], target if isfinite(target) else None, max_predict_ms)
    summary["median_trials"] = runs.groupby("method").trials.median()
    return PilotResult(choice, summary, runs, kind, budget, history)


def compare_on_training(
    X,
    y,
    *,
    task,
    iid,
    methods=None,
    seeds=timed.SEEDS,
    n_splits=3,
    max_trials=None,
    seconds_per_fit=None,
    batch_size=1,
    max_predict_ms=None,
):
    """Compare procedures on paired training folds with their own inner holdouts.

    Without seconds_per_fit each method gets a fixed trial count. Otherwise
    the controller targets mean complete fit time, including refits. All
    candidates must finish six trials. An individual fit may overrun.
    """
    if iid is not True:
        raise ValueError(
            "Confirm iid=True only for exchangeable rows. Use a separate group/time design otherwise"
        )
    X, y, kind = _data(X, y, task)
    profile = _profile(X, y, kind)
    if profile["target_copies"]:
        raise ValueError(f"Check predictors that copy the target: {profile['target_copies']}")
    methods = tuple(profile["methods"] if methods is None else methods)
    if len(set(methods)) != len(methods) or len(methods) < 2 or not set(methods) <= set(PRIORITY):
        raise ValueError(f"Choose at least two distinct methods from {PRIORITY}")
    seeds = tuple(seeds)
    if (
        len(set(seeds)) != len(seeds)
        or len(seeds) < 2
        or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
    ):
        raise ValueError("Use at least two distinct integer search seeds")
    if (
        type(n_splits) is not int
        or n_splits < 2
        or (seconds_per_fit is not None and n_splits * len(seeds) > len(timed.CASES))
    ):
        raise ValueError("Use at least two folds and at most 30 fold-seed pairs per timing account")
    if type(batch_size) is not int or not 1 <= batch_size <= len(X) // n_splits:
        raise ValueError("batch_size must fit in every validation fold")
    _check_limit(seconds_per_fit)
    _check_limit(max_predict_ms)
    if max_trials is None:
        max_trials = 15 if seconds_per_fit is None else 150
    if type(max_trials) is not int or max_trials < 6:
        raise ValueError("max_trials must allow at least six trials")
    budget = {
        "min_trials": 6,
        "max_trials": max_trials,
        "seconds_per_fit": seconds_per_fit or float("inf"),
        "pilot_seconds": dict.fromkeys(("single", "stack", "selection", "refit"), 0.0),
    }
    history = {m: [] for m in methods}
    rows = []
    with threadpool_limits(1):
        for fold, (train, valid) in enumerate(_partitions(X, y, kind, n_splits)):
            for seed in seeds:
                offset = (len(rows) // len(methods)) % len(methods)
                for method in methods[offset:] + methods[:offset]:
                    model, stats = _fit(
                        X.iloc[train].reset_index(drop=True),
                        y[train],
                        kind,
                        method,
                        seed,
                        budget,
                        history[method],
                    )
                    score, latency = _measure(
                        model, X.iloc[valid].reset_index(drop=True), y[valid], METRICS[kind], batch_size
                    )
                    rows.append(
                        {
                            "fold": fold,
                            "seed": seed,
                            "method": method,
                            "score": score,
                            "trials": stats["trials"],
                            "starts": stats.get("portfolio_trials", 0),
                            "fit_s": stats["seconds"],
                            "predict_ms": latency,
                        }
                    )
                    del model
    return _result(pd.DataFrame(rows), kind, budget, history, max_predict_ms)
