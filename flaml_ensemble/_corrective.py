"""Greedy forward selection with a simplex correction after each proposal."""

from numbers import Integral

import numpy as np
from scipy.optimize import minimize


def _scoring_weights(metric):
    weights = []
    for fold in metric.folds:
        size = len(fold.target)
        weight = np.ones(size) if fold.weight is None else np.asarray(fold.weight, dtype=float)
        if weight.shape != (size,) or not np.isfinite(weight).all() or (weight < 0).any():
            raise ValueError("validation weights must be finite and nonnegative")
        if not (weight > 0).any():
            raise ValueError("each validation fold needs positive row mass")
        scaled = weight / weight.max()
        weights.append(scaled / scaled.sum() / len(metric.folds))
    return np.concatenate(weights)


def _rmse_objective(predictions, target, weights):
    weighted = (predictions - target) * np.sqrt(weights)
    weighted /= max(np.abs(weighted).max(), np.finfo(float).tiny)
    gram = weighted @ weighted.T

    def objective(mixture):
        product = gram @ mixture
        return float(mixture @ product), 2 * product

    return objective


def _log_loss_objective(predictions, labels, weights):
    sums = predictions.sum(axis=2)
    observed = predictions[:, np.arange(len(labels)), labels]
    epsilon = np.finfo(float).eps

    def objective(mixture):
        mass = mixture @ sums
        if not (mass > 0).all():
            return np.inf, np.zeros_like(mixture)
        probability = (mixture @ observed) / mass
        clipped = np.clip(probability, epsilon, 1 - epsilon)
        varying = (probability > epsilon) & (probability < 1 - epsilon)
        derivative = -weights[varying] / (clipped[varying] * mass[varying])
        gradient = observed[:, varying] @ derivative - sums[:, varying] @ (derivative * probability[varying])
        return float(-(weights @ np.log(clipped))), gradient

    return objective


def _correction(objective, initial):
    try:
        result = minimize(
            objective,
            initial,
            jac=True,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * len(initial),
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)},
            options={"maxiter": 80, "ftol": 1e-12},
        )
    except (ValueError, FloatingPointError):
        return None, "optimization_failure"
    if not result.success:
        return None, "optimization_failure"
    solution = result.x
    if not np.isfinite(solution).all() or (solution < -1e-8).any() or abs(solution.sum() - 1) > 1e-8:
        return None, "infeasible_solution"
    solution = np.where(solution >= 1e-9, solution, 0.0)
    return solution / solution.sum(), "success"


def _score(metric, prediction):
    if metric.classes is not None:
        total = prediction.sum(axis=1, keepdims=True)
        if not np.isfinite(total).all() or (total <= 0).any():
            return np.inf
        prediction = prediction / total
    try:
        score = metric.score(prediction)
    except ValueError:
        return np.inf
    return float(score) if np.isfinite(score) else np.inf


def _improved(new, old):
    return new < old and not np.isclose(new, old, rtol=1e-12, atol=0.0)


def corrective_weights(predictions, metric, *, iterations, max_candidates):
    """Propose a new member, then optimize and validate weights on the active set.

    Squared error gives a regression surrogate. Deployments are compared using
    the true mean of fold RMSEs. Log loss uses clipped, row-normalized mixture
    probabilities. The returned trace records attempted proposals in input order.
    """
    if metric.metric not in {"rmse", "log_loss"}:
        raise ValueError("fully corrective selection supports rmse and log_loss")
    for name, value in (("iterations", iterations), ("max_candidates", max_candidates)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    matrix = np.asarray(predictions, dtype=float)
    classification = metric.metric == "log_loss"
    if matrix.ndim != (3 if classification else 2) or not all(matrix.shape):
        raise ValueError("expected a nonempty candidate-by-row validation matrix with classes for log_loss")
    if not metric.folds or sum(len(fold.target) for fold in metric.folds) != matrix.shape[1]:
        raise ValueError("prediction rows must match the recorded folds")
    row_weights = _scoring_weights(metric)
    target = np.concatenate([fold.target for fold in metric.folds])
    if classification:
        classes = np.asarray(metric.classes)
        if classes.shape != (matrix.shape[2],):
            raise ValueError("class columns must match the recorded classes")
        class_match = target[:, None] == classes[None, :]
        if not (class_match.sum(axis=1) == 1).all():
            raise ValueError("validation targets must match the recorded classes")
        target = class_match.argmax(axis=1)

    scores = {}
    for index, prediction in enumerate(matrix):
        if not np.isfinite(prediction).all() or (classification and (prediction < 0).any()):
            continue
        score = _score(metric, prediction)
        if np.isfinite(score):
            scores[index] = score
    order = sorted(scores, key=scores.__getitem__)[:max_candidates]
    if not order:
        raise ValueError("no candidates have valid predictions and a finite individual score")

    first = order[0]
    weights = np.zeros(len(matrix))
    weights[first] = 1.0
    prediction = matrix[first]
    score = scores[first]
    trace = [{"proposed": first, "active": [first], "removed": [], "score": score, "source": "initial"}]
    tried = set()
    for size in range(2, iterations + 1):
        available = [index for index in order if not weights[index] and index not in tried]
        if not available:
            break
        fraction = 1.0 / size
        proposals = [_score(metric, (1 - fraction) * prediction + fraction * matrix[i]) for i in available]
        proposed = available[int(np.argmin(proposals))]
        tried.add(proposed)

        active = np.flatnonzero(weights)
        support = np.r_[active, proposed]
        support_predictions = matrix[support]
        objective_factory = _log_loss_objective if classification else _rmse_objective
        objective = objective_factory(support_predictions, target, row_weights)
        initial = weights[support] * (1 - fraction)
        initial[-1] = fraction
        proposal = np.tensordot(initial, support_predictions, axes=1)
        proposal_score = _score(metric, proposal)
        solution, status = _correction(objective, initial)
        optimized_score = (
            _score(metric, np.tensordot(solution, support_predictions, axes=1))
            if solution is not None
            else np.inf
        )
        source = "unchanged"
        update = None
        if _improved(proposal_score, score):
            update, score, source = initial, proposal_score, "proposal"
        if _improved(optimized_score, score):
            update, score, source = solution, optimized_score, "optimization"
        if update is not None:
            weights[support] = update
            prediction = (
                proposal if source == "proposal" else np.tensordot(update, support_predictions, axes=1)
            )
            tried.clear()
        trace.append(
            {
                "proposed": proposed,
                "active": np.flatnonzero(weights).tolist(),
                "removed": active[weights[active] == 0].tolist(),
                "proposal_score": proposal_score if np.isfinite(proposal_score) else None,
                "optimized_score": optimized_score if np.isfinite(optimized_score) else None,
                "optimizer_status": status,
                "source": source,
                "score": score,
            }
        )

    trajectory = [step["proposed"] for step in trace]
    return weights, {
        "score": score,
        "trace": trace,
        "trajectory": trajectory,
        "indices": [index for index in dict.fromkeys(trajectory) if weights[index] > 0],
    }
