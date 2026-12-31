"""Diagnostics for comparing procedures on supplied held-out predictions."""

import numpy as np

from ._bootstrap import bootstrap_selection_bias
from ._capture import Fold, ValidationMetric
from .voting import _class_positions


def estimate_selection_bias(
    y, *, single, vote, stack, metric, classes=None, fold_ids=None, sample_weight=None, repeats=20, seed=42
):
    """Estimate selection optimism using paired, genuinely out-of-fold predictions.

    All three procedures must have excluded each scored row from their entire
    training and tuning pipeline. Use class probability matrices in the supplied
    classes order or one-dimensional regression predictions. Fold IDs group the
    rows for equal-weight fold averaging. The returned estimate conditions on
    the fixed predictions supplied by the caller.
    """
    target = np.asarray(y)
    if target.ndim != 1 or len(target) < 2:
        raise ValueError("y must be a one-dimensional array with at least two rows")
    if metric not in ("roc_auc", "log_loss", "rmse"):
        raise ValueError("Use roc_auc, log_loss or rmse.")
    columns = None
    if metric == "rmse":
        if classes is not None or not np.isfinite(target.astype(float)).all():
            raise ValueError("Use finite regression targets without classes.")
        target = target.astype(float)
    else:
        if classes is None:
            raise ValueError("Provide classes in probability column order.")
        mapping = _class_positions(classes)
        if len(mapping) < 2 or (metric == "roc_auc" and len(mapping) != 2):
            raise ValueError("Classification needs at least two classes and roc_auc needs exactly two.")
        try:
            target = np.asarray([mapping[item] for item in target])
        except KeyError as exc:
            raise ValueError("Unknown class in y.") from exc
        columns = np.arange(len(mapping))
    labels = np.zeros(len(target), dtype=int) if fold_ids is None else np.asarray(fold_ids)
    if labels.shape != target.shape:
        raise ValueError("fold_ids must align with y.")
    weights = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    if weights is not None and (
        weights.shape != target.shape or not np.isfinite(weights).all() or np.any(weights < 0)
    ):
        raise ValueError("sample_weight requires one finite nonnegative number per row.")
    parts = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    order = np.concatenate(parts)
    if len(order) != len(target) or any(not len(p) for p in parts):
        raise ValueError("fold_ids must identify a fold for each row.")
    scorer = ValidationMetric(metric, columns, len(parts))
    for ix in parts:
        w = None if weights is None else weights[ix]
        if w is not None and not np.any(w > 0):
            raise ValueError("Each fold needs positive row mass.")
        scorer.folds.append(Fold(target[ix], w, ix))
    arrays = []
    for raw in (single, vote, stack):
        preds = np.asarray(raw, dtype=float)
        shape = (len(target),) if columns is None else (len(target), len(columns))
        if preds.shape != shape or not np.isfinite(preds).all():
            raise ValueError("Each procedure must supply aligned, finite predictions.")
        if columns is not None and (np.any(preds < 0) or not np.allclose(preds.sum(axis=1), 1.0, rtol=1e-7)):
            raise ValueError("Each probability row must be nonnegative and sum to one.")
        arrays.append(preds[order])
    return bootstrap_selection_bias(*arrays, scorer, repeats=repeats, seed=seed)
