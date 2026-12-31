"""Exact decision-only exits for the supported FLAML tree classifiers."""

from math import fsum

import numpy as np
from flaml.automl import model as flaml_model
from pandas import DataFrame
from scipy.sparse import issparse
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from .voting import _row_count, aligned_proba


def _sklearn_tree(estimator):
    return type(estimator) in (flaml_model.RandomForestEstimator, flaml_model.ExtraTreesEstimator)


def _bounded_classifier(estimator):
    # Exact types keep custom probability and preprocessing methods out of the
    # certified path. The default tree objectives emit scores in [0, 1].
    if type(estimator) is flaml_model.LGBMEstimator:
        fitted = estimator.model
        return type(fitted) is flaml_model.LGBMClassifier and fitted.objective_ in ("binary", "multiclass")
    if _sklearn_tree(estimator):
        fitted = estimator.model
        return type(fitted) in (RandomForestClassifier, ExtraTreesClassifier) and fitted.n_jobs == 1
    return False


def _subsettable(X):
    if isinstance(X, np.ndarray):
        # FLAML derives category codes per prediction batch for object arrays.
        return X.ndim == 2 and X.dtype.kind in "buif"
    return isinstance(X, DataFrame) or (issparse(X) and X.format in ("csr", "csc"))


def _overflows_float32(X):
    with np.errstate(over="ignore"):
        if isinstance(X, DataFrame):
            # FLAML converts categorical columns to codes before sklearn's
            # validation. Only floating columns can exceed the float32 range.
            values = X.select_dtypes(include="floating").to_numpy(dtype=float, na_value=np.nan)
        else:
            values = X.data if issparse(X) else X
        if values.dtype.kind != "f":
            return False
        extremes = np.array([np.nanmin(values, initial=0), np.nanmax(values, initial=0)])
        return not np.isfinite(extremes.astype(np.float32)).all()


def _diagnostics(evaluated, possible, reason=None):
    return {
        "evaluated_rows": evaluated,
        "possible_rows": possible,
        "skipped_rows": possible - evaluated,
        "reason": reason,
    }


def predict_early(vote, X):
    """Predict labels with a strict upper bound on unevaluated vote weights.

    X is already transformed by AutoML. Supported members are the fitted
    FLAML Random Forest, Extra Trees and standard LightGBM classifiers.
    Other members and regression use the ordinary prediction path.
    """
    count = _row_count(X)
    active = np.flatnonzero(vote.weights)
    possible = count * len(active)
    classes = getattr(vote, "classes_", None)
    if classes is None or len(classes) < 2 or len(active) < 2 or count == 0:
        return vote.predict(X), _diagnostics(possible, possible, "no_early_exit_opportunity")
    if not _subsettable(X):
        return vote.predict(X), _diagnostics(possible, possible, "unsupported_input")
    canonical = set(classes)
    if not all(
        _bounded_classifier(vote.estimators[i]) and set(vote.estimators[i].classes_) <= canonical
        for i in active
    ):
        return vote.predict(X), _diagnostics(possible, possible, "unsupported_classifier")

    order = active[np.argsort(-vote.weights[active], kind="stable")]
    if (
        not _sklearn_tree(vote.estimators[order[0]])
        and any(_sklearn_tree(vote.estimators[i]) for i in order[1:])
        and _overflows_float32(X)
    ):
        # LightGBM can accept values a skipped sklearn tree would reject.
        return vote.predict(X), _diagnostics(possible, possible, "unsupported_input")
    weights = vote.weights[order]
    tails = np.cumsum(weights[::-1])[::-1]
    # Both orders sum nonnegative rounded products bounded by the vote mass.
    # This guard covers the two class sums in each order, the tail sum, the
    # margin subtraction, and rounding when the ordinary vote normalizes.
    mass = max(1.0, fsum(weights))
    guard = 16 * (len(active) + 2) * np.finfo(float).eps * mass
    rows = np.arange(count)
    labels = np.empty(count, dtype=classes.dtype)
    partial = np.zeros((count, len(classes)))
    evaluated = 0
    cached = {}

    for position, (i, weight) in enumerate(zip(order, weights)):
        subset = X
        if len(rows) < count:
            subset = X.iloc[rows] if isinstance(X, DataFrame) else X[rows]
        cached[i] = weight * aligned_proba(vote.estimators[i], subset, classes)
        evaluated += len(rows)
        if position == len(active) - 1:
            # Preserve the same normalization and class tie-breaking even if
            # adding the members in weight order changes a near tie.
            total = np.zeros_like(partial)
            for original_index in active:
                total += cached[original_index]
            total /= total.sum(axis=1, keepdims=True)
            labels[rows] = classes[total.argmax(axis=1)]
            break

        partial += cached[i]
        leaders = partial.argmax(axis=1)
        runner_up = np.partition(partial, -2, axis=1)[:, -2]
        margins = partial[np.arange(len(rows)), leaders] - runner_up
        stop = margins > tails[position + 1] + guard
        if not stop.any():
            continue
        labels[rows[stop]] = classes[leaders[stop]]
        if stop.all():
            break
        keep = ~stop
        rows = rows[keep]
        partial = partial[keep]
        for index, weighted in cached.items():
            cached[index] = weighted[keep]

    return labels, _diagnostics(evaluated, possible)
