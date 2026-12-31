"""Select a deployable static vote using validation scores and cost profiles."""

from math import fsum, isfinite
from numbers import Integral, Real

import numpy as np

_COST_FIELDS = ("latency_ms", "bytes", "refit_seconds")


class CostInfeasibleError(ValueError):
    """No scored alternative satisfies all cost caps."""

    def __init__(self, diagnostics):
        limits = ", ".join(f"{name} <= {cap}" for name, cap in diagnostics["caps"].items() if cap is not None)
        message = (
            f"No valid vote satisfies the cost policy caps ({limits})."
            if limits
            else "The cost policy found no vote with a finite validation score."
        )
        super().__init__(message)
        self.diagnostics = diagnostics


def _profile(profiles, index):
    profile = profiles[index]
    result = {}
    for key in _COST_FIELDS:
        value = None if profile is None else profile.get(key)
        expected = Integral if key == "bytes" else Real
        if isinstance(value, bool) or not isinstance(value, expected) or not isfinite(value) or value < 0:
            raise ValueError(f"Candidate {index} needs a finite nonnegative cost profile for {key}.")
        result[key] = int(value) if key == "bytes" else float(value)
    return result


def _validation_score(predictions, metric, weights):
    # Match the order and normalization of the deployed WeightedVote.
    scaled = weights / weights.max()
    normalized = scaled / scaled.sum()
    prediction = sum(weight * pred for weight, pred in zip(normalized, predictions, strict=True))
    if not np.isfinite(prediction).all():
        return None
    if metric.classes is not None:
        masses = prediction.sum(axis=1, keepdims=True)
        if (prediction < 0).any() or not np.isfinite(masses).all() or (masses <= 0).any():
            return None
        prediction /= masses
    try:
        score = metric.score(prediction)
    except (ValueError, FloatingPointError):
        return None
    return float(score) if np.isfinite(score) else None


def _frontier(points, direction):
    objectives = [(direction * point["score"], *(point[name] for name in _COST_FIELDS)) for point in points]
    result = []
    for point, current in zip(points, objectives, strict=True):
        dominated = any(
            other != current and all(value <= limit for value, limit in zip(other, current, strict=True))
            for other in objectives
        )
        if not dominated:
            result.append(point)
    return result


def choose_cost(predictions, metric, *, base, weights, profiles, groups, policy):
    """Choose among singletons, every greedy prefix and the proposed final vote.

    Merge weights for equal effective configurations into their first library
    representative before scoring or costing. Apply the three inclusive caps,
    then allow score_tolerance of deterioration from the best cap-feasible score.
    Choose by latency, bytes, refit seconds, score and stable alternative order.
    """
    matrix = np.asarray(predictions, dtype=float)
    classification = metric.classes is not None
    if matrix.ndim != (3 if classification else 2) or not all(matrix.shape):
        raise ValueError("Cost selection requires a nonempty candidate-by-row validation matrix.")
    count = len(matrix)
    if len(profiles) != count or len(groups) != count:
        raise ValueError("Cost profiles and configuration groups must match the candidate count.")
    if any(
        isinstance(group, bool) or not isinstance(group, Integral) or not 0 <= group <= index
        for index, group in enumerate(groups)
    ) or any(groups[group] != group for group in groups):
        raise ValueError(
            "Configuration groups must point to the first candidate with the same configuration."
        )
    candidate_profiles = {int(group): _profile(profiles, group) for group in dict.fromkeys(groups)}
    weights = np.asarray(weights, dtype=float)
    if (
        weights.shape != (count,)
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or not np.isclose(weights.sum(), 1.0, rtol=0.0, atol=1e-8)
    ):
        raise ValueError("Cost selection requires finite nonnegative vote weights with unit mass.")

    caps = {
        "latency_ms": None if policy.max_latency_ms is None else float(policy.max_latency_ms),
        "bytes": policy.max_bytes,
        "refit_seconds": None if policy.max_refit_seconds is None else float(policy.max_refit_seconds),
    }
    alternatives = {}
    order = np.array(list(dict.fromkeys((*base.indices, *range(count)))), dtype=int)

    def add(candidate_weights, origin):
        merged = np.bincount(groups, weights=candidate_weights, minlength=count)
        merged /= merged.sum()
        indices = order[merged[order] > 0]
        active = merged[indices]
        key = tuple(zip(indices, active, strict=True))
        if key in alternatives:
            alternatives[key]["origins"].append(origin)
            return
        configurations = [candidate_profiles[index] for index in indices]
        costs = {
            "latency_ms": fsum(profile["latency_ms"] for profile in configurations),
            "bytes": sum(profile["bytes"] for profile in configurations),
            "refit_seconds": fsum(profile["refit_seconds"] for profile in configurations),
        }
        score = _validation_score(matrix[indices], metric, active)
        over_caps = [name for name, cap in caps.items() if cap is not None and costs[name] > cap]
        alternatives[key] = {
            "origins": [origin],
            "indices": indices.tolist(),
            "weights": active.tolist(),
            "score": score,
            **costs,
            "feasible": score is not None and not over_caps,
            "over_caps": over_caps,
            "within_score_tolerance": False,
        }

    one = np.zeros(count)
    for index in range(count):
        one[index] = 1.0
        add(one, {"kind": "singleton", "candidate": index})
        one[index] = 0.0
    counts = np.zeros(count)
    for size, index in enumerate(base.trajectory, 1):
        counts[index] += 1
        add(counts / size, {"kind": "prefix", "size": size})
    add(weights, {"kind": "final"})

    points = list(alternatives.values())
    direction = -1 if metric.maximize else 1
    frontier = _frontier([point for point in points if point["score"] is not None], direction)
    feasible = [point for point in points if point["feasible"]]
    best = min((direction * point["score"] for point in feasible), default=None)
    if best is not None:
        for point in feasible:
            point["within_score_tolerance"] = direction * point["score"] <= best + policy.score_tolerance
    chosen = min(
        (point for point in frontier if point["within_score_tolerance"]),
        key=lambda point: (*(point[name] for name in _COST_FIELDS), direction * point["score"]),
        default=None,
    )
    diagnostics = {
        "caps": caps,
        "score_tolerance": float(policy.score_tolerance),
        "feasible": chosen is not None,
        "best_feasible_score": None if best is None else direction * best,
        "chosen": chosen,
        "frontier": frontier,
        "alternatives": points,
    }
    if chosen is None:
        raise CostInfeasibleError(diagnostics)
    result = np.zeros(count)
    result[chosen["indices"]] = chosen["weights"]
    return result, diagnostics
