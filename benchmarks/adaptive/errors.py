"""Measure row-level gains from adding each candidate to a pilot vote."""

from math import ceil

import numpy as np

from ..study105.selection import _validation

CANDIDATE_SHARE = 0.25
HARD_FRACTION = 0.25


def _ranking_errors(score, target):
    """Return each row's pair loss without constructing the pairs."""
    positive = target == 1
    negatives = score[~positive]
    positives = score[positive]
    sorted_negatives = np.sort(negatives)
    sorted_positives = np.sort(positives)

    left = np.searchsorted(sorted_negatives, positives, side="left")
    right = np.searchsorted(sorted_negatives, positives, side="right")
    errors = np.empty_like(score)
    errors[positive] = (len(negatives) - right + 0.5 * (right - left)) / len(negatives)

    left = np.searchsorted(sorted_positives, negatives, side="left")
    right = np.searchsorted(sorted_positives, negatives, side="right")
    errors[~positive] = (left + 0.5 * (right - left)) / len(positives)
    return errors


def _row_errors(metric, prediction, target):
    if metric == "rmse":
        return np.square(prediction - target)
    mass = prediction.sum(axis=1)
    if not np.isfinite(mass).all() or np.any(mass <= 0):
        raise ValueError("Classification predictions require positive finite row sums.")
    if metric == "roc_auc":
        return _ranking_errors(prediction[:, 1] / mass, target)
    probability = prediction[np.arange(len(target)), target] / mass
    epsilon = np.finfo(float).eps
    return -np.log(np.clip(probability, epsilon, 1 - epsilon))


def _hard_quartile(errors):
    """Share the exact quarter of available row mass evenly across cutoff ties."""
    quota = len(errors) * HARD_FRACTION
    rank = len(errors) - ceil(quota)
    cutoff = np.partition(errors, rank)[rank]
    above = errors > cutoff
    tied = errors == cutoff
    weights = above.astype(float)
    weights[tied] = (quota - np.count_nonzero(above)) / np.count_nonzero(tied)
    return weights / quota


def gains(metric, block, weights):
    """Return holdout-only positive gains, base and hard weights, and diagnostics.

    AUC row losses use the opposite-class scores from the same mixture. The
    base and hard distributions each give half their mass to each class for
    AUC. The clipped positive gains describe coverage on the pilot holdout.
    """
    if metric not in ("roc_auc", "log_loss", "rmse"):
        raise ValueError(f"Unsupported study metric {metric!r}.")
    (predictions,), scorer, _ = _validation(metric, [block])
    target = scorer.folds[0].target
    weights = np.asarray(weights, dtype=float)
    if (
        weights.shape != (len(predictions),)
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or not np.isclose(weights.sum(), 1, atol=1e-8, rtol=0)
    ):
        raise ValueError("The pilot needs finite nonnegative trial weights that sum to one.")
    if not np.isfinite(predictions).all() or (metric != "rmse" and np.any(predictions < 0)):
        raise ValueError("Validation predictions must be finite and classification predictions nonnegative.")

    active = np.flatnonzero(weights)
    pilot = np.tensordot(weights[active], predictions[active], axes=1)
    pilot_errors = _row_errors(metric, pilot, target)
    if not np.isfinite(pilot_errors).all():
        raise ValueError("Pilot row losses must be finite.")

    groups = (target == 0, target == 1) if metric == "roc_auc" else (slice(None),)
    base, hard = np.empty(len(target)), np.empty(len(target))
    for rows in groups:
        errors = pilot_errors[rows]
        base[rows] = 1 / (len(groups) * len(errors))
        hard[rows] = _hard_quartile(errors) / len(groups)
    pilot_error = float(base @ pilot_errors)

    matrix = np.empty(predictions.shape[:2])
    for index, candidate in enumerate(predictions):
        # This form preserves an unchanged prediction exactly.
        blend = pilot + CANDIDATE_SHARE * (candidate - pilot)
        blended_errors = _row_errors(metric, blend, target)
        np.subtract(pilot_errors, blended_errors, out=matrix[index])
        np.maximum(matrix[index], 0, out=matrix[index])
    if pilot_error > 0:
        matrix /= pilot_error

    detail = {
        "pilot_error": pilot_error,
        "hard_rows": int(np.count_nonzero(hard)),
        "hard_error": float(hard @ pilot_errors),
        "max_gain": float(((base + hard) / 2) @ matrix.max(axis=0)),
    }
    return matrix, base, hard, detail
