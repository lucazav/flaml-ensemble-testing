"""Single-start greedy selection over cached validation predictions."""

from collections import Counter
from collections.abc import Callable
from numbers import Integral

import numpy as np

from flaml_ensemble.selection import SelectionResult


def _tied(value: float, best: float) -> bool:
    return bool(np.isclose(value, best, rtol=1e-14, atol=1e-15))


def select_greedy(
    predictions: np.ndarray,
    score: Callable[[np.ndarray], float],
    *,
    maximize: bool,
    iterations: int,
    max_members: int | None,
    classification: bool,
) -> SelectionResult:
    """Return the earliest best vote and the full sequence of greedy picks.

    The input has candidate and row axes, followed by class for classification.
    The caller supplies one prediction per distinct configuration and a scorer
    such as `ValidationMetric.score` that respects the validation fold boundaries.
    Indices refer to the original input. The member cap limits distinct indices,
    and repeated picks increase the selected member's weight.
    """
    limits = {"iterations": iterations}
    if max_members is not None:
        limits["max_members"] = max_members
    for name, value in limits.items():
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    matrix = np.asarray(predictions, dtype=float)
    if matrix.ndim != (3 if classification else 2) or not all(matrix.shape):
        shape = "(n_candidates, n_rows, n_classes)" if classification else "(n_candidates, n_rows)"
        raise ValueError(f"predictions must have nonempty shape {shape}")

    direction = 1 if maximize else -1

    def evaluate(averaged: np.ndarray) -> float:
        if classification:
            averaged /= averaged.sum(axis=1, keepdims=True)
        value = direction * float(score(averaged))
        return value if np.isfinite(value) else -np.inf

    individual_scores = {}
    for index, prediction in enumerate(matrix):
        if not np.isfinite(prediction).all():
            continue
        if classification and ((prediction < 0).any() or not (prediction > 0).any(axis=1).all()):
            continue
        value = evaluate(prediction.copy())
        if np.isfinite(value):
            individual_scores[index] = value
    if not individual_scores:
        raise ValueError("no candidates have valid predictions and a finite individual score")

    ranked = sorted(individual_scores, key=individual_scores.__getitem__, reverse=True)
    winner = ranked[0]
    best_value = individual_scores[winner]
    best_size = 1
    trajectory = [winner]
    active = {winner}
    running_sum = matrix[winner].copy()

    for size in range(2, iterations + 1):
        eligible = ranked if len(active) != max_members else [index for index in ranked if index in active]
        values = {}
        for index in eligible:
            averaged = running_sum + matrix[index]
            averaged /= size
            values[index] = evaluate(averaged)

        strongest = max(values.values())
        # Compare ties to the strongest score so that near ties cannot chain.
        # The stable individual ranking breaks ties within each group.
        chosen = min(
            (index for index in eligible if _tied(values[index], strongest)),
            key=lambda index: index not in active,
        )
        trajectory.append(chosen)
        active.add(chosen)
        running_sum += matrix[chosen]
        value = values[chosen]
        if value > best_value and not _tied(value, best_value):
            best_value = value
            best_size = size

    counts = Counter(trajectory[:best_size])
    return SelectionResult(
        indices=tuple(counts),
        weights=tuple(count / best_size for count in counts.values()),
        score=direction * best_value,
        trajectory=tuple(trajectory),
        best_size=best_size,
    )
