"""Replay the study's Caruana selection arms on held-out predictions."""

import numpy as np
from scipy.special import expit

from flaml_ensemble._capture import Fold, ValidationMetric
from flaml_ensemble._corrective import _correction, _log_loss_objective
from flaml_ensemble._fast import select_fast
from flaml_ensemble.selection import select_ensemble

ARMS = (
    "single",
    "original",
    "fast",
    "guard",
    "continuous",
    "metric",
    "regularized",
    "repeated",
    "repeat_reg",
    "stable",
    "full",
)
REPEATED_ARMS = ("repeated", "repeat_reg", "stable", "full")
GREEDY_ITERATIONS = 15
GREEDY_CANDIDATES = 50
OPTIMIZATION_CANDIDATES = 15
PAIR_SEED = 105
PAIR_CAP = 2048
RANKING_SCALE = 10.0
REGULARIZATION = 0.02


def _validation(metric, blocks):
    matrices, targets, losses = zip(*blocks, strict=True)
    matrices = tuple(np.asarray(matrix, dtype=float) for matrix in matrices)
    targets = tuple(np.asarray(target) for target in targets)
    losses = np.asarray(losses, dtype=float)
    shape = matrices[0].shape
    classification = metric != "rmse"
    if len(shape) != (3 if classification else 2) or not all(shape):
        raise ValueError("Expected predictions in trial-by-row order with class columns for classification.")
    if losses.shape != (len(blocks), shape[0]) or not np.isfinite(losses).all():
        raise ValueError("Each block needs one finite cached loss per trial.")

    classes = None
    if classification:
        if shape[2] < 2 or (metric == "roc_auc" and shape[2] != 2):
            raise ValueError(f"Unexpected number of class columns for {metric}.")
        classes = np.arange(shape[2])
    for matrix, target in zip(matrices, targets, strict=True):
        if (
            matrix.ndim != len(shape)
            or matrix.shape[0] != shape[0]
            or matrix.shape[2:] != shape[2:]
            or not matrix.shape[1]
            or target.shape != (matrix.shape[1],)
        ):
            raise ValueError("Validation blocks must align on trials, rows and classes.")
        if classification and not np.isin(target, classes).all():
            raise ValueError("Target values must be encoded as class column indices.")
        if metric == "roc_auc" and np.all(target == target[0]):
            raise ValueError("ROC AUC requires both classes in every validation block.")
        if not classification and not np.isfinite(target).all():
            raise ValueError("Regression targets must be finite.")

    scorer = ValidationMetric(metric, classes, len(blocks))
    scorer.folds = [
        Fold(target.astype(int, copy=False) if classification else target, None, None) for target in targets
    ]
    return matrices, scorer, losses


def _fold_losses(scorer, matrices, weights):
    active = np.flatnonzero(weights)
    losses = []
    for matrix, fold in zip(matrices, scorer.folds, strict=True):
        mixture = np.tensordot(weights[active], matrix[active], axes=1)
        if scorer.classes is not None:
            mixture /= mixture.sum(axis=1, keepdims=True)
        losses.append(float(scorer.loss(fold, mixture)))
    return np.asarray(losses)


def _greedy(arm, matrices, scorer, mean_losses):
    matrix = matrices[0] if len(matrices) == 1 else np.concatenate(matrices, axis=1)
    options = {
        "iterations": min(GREEDY_ITERATIONS, len(matrix)),
        "max_candidates": GREEDY_CANDIDATES,
    }
    if arm == "original":
        details = {"selector": "reference"}
        result = select_ensemble(
            matrix,
            scorer.score,
            maximize=scorer.maximize,
            classification=scorer.classes is not None,
            **options,
        )
    else:
        details = {"selector": "accelerated"}
        result = select_fast(matrix, scorer, losses=mean_losses, diagnostics=details, **options)
    weights = np.zeros(len(matrix))
    weights[list(result.indices)] = result.weights
    details.update(
        trajectory=list(result.trajectory),
        best_size=result.best_size,
        prefix_loss=scorer.natural(result.score),
    )
    return weights, details


def _squared_objective(predictions, targets, *, binary):
    scale = 1.0 if binary else float(np.mean([np.var(target) for target in targets]))
    if scale <= 0 or not np.isfinite(scale):
        scale = 1.0
    n = len(predictions[0])
    gram = np.zeros((n, n))
    for block, target in zip(predictions, targets, strict=True):
        values = block[:, :, 1] if binary else block
        residual = (values - target) / np.sqrt(scale * len(target))
        gram += residual @ residual.T
    gram /= len(targets)

    def objective(weights):
        product = gram @ weights
        return float(weights @ product), 2 * product

    return objective


def _ranking_objective(predictions, targets):
    pair_differences = []
    for index, (block, target) in enumerate(zip(predictions, targets, strict=True)):
        positive = np.flatnonzero(target == 1)
        negative = np.flatnonzero(target == 0)
        population = len(positive) * len(negative)
        if population > PAIR_CAP:
            rng = np.random.default_rng([PAIR_SEED, index])
            pairs = rng.choice(population, size=PAIR_CAP, replace=False)
        else:
            pairs = np.arange(population)
        pos = positive[pairs // len(negative)]
        neg = negative[pairs % len(negative)]
        pair_differences.append(RANKING_SCALE * (block[:, pos, 1] - block[:, neg, 1]))

    def objective(weights):
        value = 0.0
        gradient = np.zeros_like(weights)
        for differences in pair_differences:
            margins = -np.einsum("i,ij->j", weights, differences)
            value += np.logaddexp(0.0, margins).mean()
            gradient -= np.einsum("ij,j->i", differences, expit(margins)) / len(margins)
        return float(value / len(targets)), gradient / len(targets)

    return objective, [differences.shape[1] for differences in pair_differences]


def _objective(arm, metric, matrices, scorer):
    targets = [fold.target for fold in scorer.folds]
    if metric == "roc_auc" and arm != "continuous":
        objective, pair_counts = _ranking_objective(matrices, targets)
        return objective, {"surrogate": "pairwise_logistic", "pair_counts": pair_counts}
    if metric == "log_loss":
        observations = [np.full(len(target), 1.0 / (len(targets) * len(target))) for target in targets]
        objective = _log_loss_objective(
            np.concatenate(matrices, axis=1) if len(matrices) > 1 else matrices[0],
            np.concatenate(targets),
            np.concatenate(observations),
        )
        return objective, {"surrogate": "negative_log_likelihood"}
    binary = metric == "roc_auc"
    return _squared_objective(matrices, targets, binary=binary), {
        "surrogate": "brier" if binary else "mean_squared_error"
    }


def _optimize(arm, metric, matrices, scorer, ranking, greedy_weights):
    support = np.union1d(ranking[:OPTIMIZATION_CANDIDATES], np.flatnonzero(greedy_weights))
    initial = greedy_weights[support]
    objective, details = _objective(arm, metric, [matrix[support] for matrix in matrices], scorer)
    penalty = REGULARIZATION if arm in ("regularized", "repeat_reg", "stable", "full") else 0.0

    def penalized(weights):
        value, gradient = objective(weights)
        delta = weights - initial
        return value + penalty * (delta @ delta), gradient + 2 * penalty * delta

    solution, status = _correction(penalized if penalty else objective, initial)
    details.update(support=support.tolist(), penalty=penalty, status=status, accepted=False)
    if solution is None:
        return None, details
    weights = np.zeros_like(greedy_weights)
    weights[support] = solution
    return weights, details


def _tolerance(metric, reference):
    return 1e-12 if metric == "roc_auc" else 1e-12 * np.abs(reference)


def _stability(metric, gains, baseline):
    average_gain = float(gains.mean())
    improved_folds = int(np.count_nonzero(gains > _tolerance(metric, baseline)))
    standard_error = float(np.std(gains, ddof=1) / np.sqrt(len(gains)))
    return {
        "fold_gains": gains.tolist(),
        "mean_gain": average_gain,
        "improved_folds": improved_folds,
        "standard_error": standard_error,
        "accepted": bool(
            improved_folds >= 2 and average_gain - standard_error > _tolerance(metric, baseline.mean())
        ),
    }


def select(arm, metric, blocks):
    """Return dense weights in trial order and JSON-native validation diagnostics.

    Each block contains predictions, encoded targets and cached native losses in
    trial order. Repeated arms average three equally weighted validation blocks.
    """
    if arm not in ARMS:
        raise ValueError(f"Unknown study arm {arm!r}.")
    if metric not in ("roc_auc", "log_loss", "rmse"):
        raise ValueError(f"Unsupported study metric {metric!r}.")
    expected_blocks = 3 if arm in REPEATED_ARMS else 1
    if len(blocks) != expected_blocks:
        raise ValueError(f"The {arm} arm requires {expected_blocks} validation block(s).")
    matrices, scorer, cached_losses = _validation(metric, blocks)
    mean_losses = cached_losses.mean(axis=0)
    ranking = np.argsort(mean_losses, kind="stable")[:GREEDY_CANDIDATES]
    single = int(ranking[0])
    single_weights = np.zeros(len(mean_losses))
    single_weights[single] = 1.0
    single_losses = cached_losses[:, single]
    details = {
        "arm": arm,
        "metric": metric,
        "candidate_count": len(mean_losses),
        "single_trial": single,
        "single_validation_loss": float(mean_losses[single]),
    }
    weights, losses, source = single_weights, single_losses, "single"
    if arm != "single":
        weights, details["greedy"] = _greedy(arm, matrices, scorer, mean_losses)
        losses, source = _fold_losses(scorer, matrices, weights), "greedy"
        details["greedy"]["validation_loss"] = float(losses.mean())
    if arm in ("continuous", "metric", "regularized", "repeat_reg", "stable", "full"):
        proposal, optimization = _optimize(arm, metric, matrices, scorer, ranking, weights)
        details["optimization"] = optimization
        if proposal is not None:
            proposed_losses = _fold_losses(scorer, matrices, proposal)
            gains = losses - proposed_losses
            accepted = bool(gains.mean() > _tolerance(metric, losses.mean()))
            optimization.update(validation_loss=float(proposed_losses.mean()), improved=accepted)
            if arm in ("stable", "full"):
                details["stability"] = stability = _stability(metric, gains, losses)
                accepted = stability["accepted"]
            if accepted:
                weights, losses, source = proposal, proposed_losses, "optimization"
                optimization["accepted"] = True
        elif arm in ("stable", "full"):
            details["stability"] = {"accepted": False, "reason": "optimization_failed"}
    if arm in ("guard", "full"):
        ensemble_loss = float(losses.mean())
        switched = bool(ensemble_loss - single_losses.mean() > _tolerance(metric, ensemble_loss))
        details["guard"] = {"applied": switched, "ensemble_validation_loss": ensemble_loss}
        if switched:
            weights, losses, source = single_weights, single_losses, "single"

    details.update(
        selected=source,
        validation_loss=float(losses.mean()),
        validation_fold_losses=losses.tolist(),
        active_trials=np.flatnonzero(weights).tolist(),
        effective_trials=float(1 / (weights @ weights)),
    )
    return weights, details
