"""Greedy ensemble selection over held-out predictions."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class SelectionResult:
    """The best prefix and the full sequence of candidate selections."""

    indices: tuple[int, ...]
    weights: tuple[float, ...]
    score: float
    trajectory: tuple[int, ...]
    best_size: int


def select_ensemble(
    predictions: np.ndarray,
    score: Callable[[np.ndarray], float],
    *,
    maximize: bool,
    iterations: int = 15,
    max_candidates: int = 50,
    classification: bool = False,
) -> SelectionResult:
    """Select a weighted vote using the metric's natural score and direction.

    Prediction axes are candidate, row and, for classification, class. Invalid
    candidates are excluded before ranking and applying the candidate cap.
    Indices refer to the original input, in order of first selection.
    """
    for name, value in (("iterations", iterations), ("max_candidates", max_candidates)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    matrix = np.asarray(predictions, dtype=float)
    if matrix.ndim != (3 if classification else 2) or not all(matrix.shape):
        shape = "(n_candidates, n_rows, n_classes)" if classification else "(n_candidates, n_rows)"
        raise ValueError(f"predictions must have nonempty shape {shape}")

    direction = 1 if maximize else -1
    individual_scores = {}
    for index, prediction in enumerate(matrix):
        if not np.isfinite(prediction).all():
            continue
        if classification and ((prediction < 0).any() or not (prediction > 0).any(axis=1).all()):
            continue
        value = float(score(prediction))
        if np.isfinite(value):
            individual_scores[index] = direction * value

    ranked = sorted(individual_scores, key=individual_scores.__getitem__, reverse=True)[:max_candidates]
    if not ranked:
        raise ValueError("no candidates have valid predictions and a finite individual score")

    best_individual = individual_scores[ranked[0]]
    threshold = best_individual * (0.95 if best_individual > 0 else 1.05)
    within_margin = sum(individual_scores[index] >= threshold for index in ranked)
    initial_size = min(5, max(1, iterations // 2), within_margin)

    def evaluate(total: np.ndarray, size: int) -> float:
        averaged = total / size
        if classification:
            averaged /= averaged.sum(axis=1, keepdims=True)
        value = direction * float(score(averaged))
        return value if np.isfinite(value) else -np.inf

    trajectory = ranked[:initial_size]
    total = matrix[trajectory].sum(axis=0)
    best_value = evaluate(total, initial_size)
    best_size = initial_size

    # Score every position as Azure does, even with one eligible candidate.
    for size in range(initial_size + 1, iterations + 1):
        # Stable individual rank breaks ties between additions.
        next_index = ranked[0]
        next_value = -np.inf
        for index in ranked:
            value = evaluate(total + matrix[index], size)
            if value > next_value:
                next_index = index
                next_value = value
        trajectory.append(next_index)
        total += matrix[next_index]
        if next_value > best_value:
            best_value = next_value
            best_size = size

    if not np.isfinite(best_value):
        raise ValueError("no ensemble prefix has a finite score")

    counts = Counter(trajectory[:best_size])
    return SelectionResult(
        indices=tuple(counts),
        weights=tuple(count / best_size for count in counts.values()),
        score=direction * best_value,
        trajectory=tuple(trajectory),
        best_size=best_size,
    )
