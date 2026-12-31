"""Accelerated greedy selection for unweighted validation folds."""

from collections import Counter
from hashlib import blake2b
from numbers import Integral

import numpy as np
from scipy.integrate import trapezoid

from ._capture import ValidationMetric
from .selection import SelectionResult, select_ensemble

_FLOAT = np.finfo(float)
_BATCH_ELEMENTS = 1 << 20


def _fold_targets(metric, matrix):
    """Return row slices and supported targets in validation order."""
    if not metric.folds or len(metric.folds) != metric.n_folds:
        return None
    if metric.metric == "rmse":
        if metric.classes is not None:
            return None
    else:
        classes = np.asarray(metric.classes)
        n_classes = matrix.shape[2]
        if (
            n_classes < 2
            or (metric.metric == "roc_auc" and n_classes != 2)
            or classes.shape != (n_classes,)
            or classes.dtype.kind not in "biu"
            or np.any(classes[1:] <= classes[:-1])
        ):
            return None

    start = 0
    folds = []
    for fold in metric.folds:
        target = np.asarray(fold.target)
        if fold.weight is not None or target.ndim != 1 or not target.size:
            return None
        if metric.metric == "rmse":
            if target.dtype.kind not in "bifu" or target.dtype.itemsize > 8 or not np.isfinite(target).all():
                return None
            target = target.astype(float, copy=False)
        else:
            if target.dtype.kind not in "biu" or not np.isin(target, classes).all():
                return None
            target = np.searchsorted(classes, target)
            if metric.metric == "roc_auc" and (target.min() == target.max()):
                return None
        stop = start + len(target)
        folds.append((slice(start, stop), target))
        start = stop
    return folds if start == matrix.shape[1] else None


def _duplicates(matrix):
    """Map bitwise-identical predictions to their first input position."""
    buckets = {}
    result = []
    for index, prediction in enumerate(matrix):
        bits = np.ascontiguousarray(prediction).view(np.uint64)
        key = blake2b(bits, digest_size=16).digest()
        matches = buckets.setdefault(key, [])
        for previous in matches:
            if np.array_equal(bits, matrix[previous].view(np.uint64)):
                result.append(previous)
                break
        else:
            matches.append(index)
            result.append(index)
    return result


def _auc_loss(probabilities, target):
    """Match the backend ROC curve, including its rounding at collinear points."""
    order = np.argsort(-probabilities, axis=1, kind="stable")
    sorted_p = np.take_along_axis(probabilities, order, axis=1)
    true = np.cumsum(target[order], axis=1)
    ends = np.ones(probabilities.shape, dtype=bool)
    ends[:, :-1] = sorted_p[:, :-1] != sorted_p[:, 1:]
    losses = np.empty(len(probabilities))
    for index, (row, mask) in enumerate(zip(true, ends)):
        tp = row[mask]
        fp = np.flatnonzero(mask) + 1 - tp
        keep = np.ones(len(fp), dtype=bool)
        keep[1:-1] = (np.diff(tp, n=2) != 0) | (np.diff(fp, n=2) != 0)
        tpr, fpr = np.zeros(keep.sum() + 1), np.zeros(keep.sum() + 1)
        tpr[1:] = tp[keep] / tp[-1]
        fpr[1:] = fp[keep] / fp[-1]
        losses[index] = 1 - trapezoid(tpr, fpr)
    return losses


def _batches(library):
    batch_size = max(1, _BATCH_ELEMENTS // library[0].size)
    for start in range(0, len(library), batch_size):
        yield slice(start, start + batch_size), library[start : start + batch_size]


def _auc_candidates(library, folds):
    def candidates(total, size, counts):
        losses = np.zeros(len(library))
        for indices, batch in _batches(library):
            averaged = (total + batch) / size
            averaged /= averaged.sum(axis=2, keepdims=True)
            if not np.isfinite(averaged).all():
                return np.arange(len(library))
            for rows, target in folds:
                losses[indices] += _auc_loss(averaged[:, rows, 1], target)
        # FLAML converts each AUC to a loss before taking the fold mean, then
        # ValidationMetric converts back. That final subtraction can create ties.
        values = 1 - losses / len(folds)
        return (values.argmax(),)

    return candidates


def _contenders(lower, upper):
    """Include every candidate whose loss interval can contain the minimum."""
    if np.isfinite(lower).all() and np.isfinite(upper).all():
        return np.flatnonzero(lower <= upper.min())
    return np.arange(len(lower))


def _log_candidates(library, folds):
    true_columns = np.concatenate([target for _, target in folds])
    rows = np.arange(len(true_columns))
    true_probabilities = np.ascontiguousarray(library[:, rows, true_columns])
    masses = library.sum(axis=2)
    # The projected denominator changes the order of sums and divisions.
    # With nonnegative probabilities this perturbs log loss only by roundoff.
    reduction_depth = max(len(target) for _, target in folds).bit_length()
    error = 32 * _FLOAT.eps * (library.shape[2] + reduction_depth + len(folds) + 1)

    def candidates(total, size, counts):
        probabilities = (total[rows, true_columns] + true_probabilities) / (total.sum(axis=1) + masses)
        np.clip(probabilities, _FLOAT.eps, 1 - _FLOAT.eps, out=probabilities)
        np.log(probabilities, out=probabilities)
        losses = np.zeros(len(library))
        for rows_in_fold, _ in folds:
            losses -= probabilities[:, rows_in_fold].mean(axis=1)
        losses /= len(folds)
        return _contenders(losses - error, losses + error)

    return candidates


def _rmse_candidates(library, folds, iterations):
    if len(library) > min(128, max(24, 4 * iterations)):
        return _direct_rmse_candidates(library, folds)

    products = []
    for rows, target in folds:
        values = library[:, rows]
        scale = max(abs(values.min()), abs(values.max()), abs(target.min()), abs(target.max()))
        # Avoid overflow in products of residuals, including intermediate sums.
        if scale > np.sqrt(_FLOAT.max / len(target)) / (4 * iterations):
            return None
        residuals = values - target
        gram = (residuals @ residuals.T) / len(target)
        norms = np.sqrt(gram.diagonal())
        products.append((gram, norms, scale, len(target)))

    def candidates(total, size, counts):
        lower, upper = np.zeros(len(library)), np.zeros(len(library))
        for gram, norms, scale, rows in products:
            cross = gram @ counts
            mse = (counts @ cross + 2 * cross + gram.diagonal()) / size**2
            # Bound dot product roundoff using residual norms. Near cancellation
            # the interval can reach zero, so score those contenders directly.
            norm = (counts @ norms + norms) / size
            product_error = 8 * _FLOAT.eps * (rows + len(library) + 4) * norm**2 + _FLOAT.tiny
            # The direct scorer averages the original predictions before
            # subtracting the target. Bound this separate source of roundoff.
            average_error = 8 * _FLOAT.eps * (size + len(folds) + 4) * scale
            lower += np.sqrt(np.maximum(mse - product_error, 0)) - average_error
            upper += np.sqrt(np.maximum(mse + product_error, 0)) + average_error
        return _contenders(lower, upper)

    return candidates


def _direct_rmse_candidates(library, folds):
    """Batch direct arithmetic when the number of Gram products is too high."""
    reduction_error = 8 * _FLOAT.eps * (max(len(target) for _, target in folds) + len(folds) + 1)

    def candidates(total, size, counts):
        losses = np.zeros(len(library))
        for indices, batch in _batches(library):
            averaged = (total + batch) / size
            for rows, target in folds:
                residuals = averaged[:, rows] - target
                np.square(residuals, out=residuals)
                losses[indices] += np.sqrt(residuals.mean(axis=1))
        error = reduction_error * losses + np.sqrt(_FLOAT.tiny)
        return _contenders(losses - error, losses + error)

    return candidates


def select_fast(
    predictions, metric: ValidationMetric, *, iterations, max_candidates, losses=None, diagnostics=None
) -> SelectionResult:
    """Select the same prefixes as the reference over supported metrics.

    Optional cached losses must be in input order and use the exact same
    metric, prediction arrays and fold aggregation as ``metric.score``.
    """
    classification = metric.classes is not None

    def reference(reason="input outside the accelerated selector's numerical safeguards"):
        if diagnostics is not None:
            diagnostics.update(selector="reference", selector_fallback_reason=reason)
        return select_ensemble(
            predictions,
            metric.score,
            maximize=metric.maximize,
            iterations=iterations,
            max_candidates=max_candidates,
            classification=classification,
        )

    if type(metric) is not ValidationMetric or metric.metric not in {"roc_auc", "log_loss", "rmse"}:
        return reference("requires unweighted roc_auc, log_loss or rmse")
    if any(fold.weight is not None for fold in metric.folds):
        return reference("sample weights require the reference selector")
    for value in (iterations, max_candidates):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            return reference()

    matrix = np.asarray(predictions, dtype=float)
    if matrix.ndim != (3 if classification else 2) or not all(matrix.shape) or not np.isfinite(matrix).all():
        return reference()
    if classification != (metric.metric != "rmse"):
        return reference()
    folds = _fold_targets(metric, matrix)
    if folds is None:
        return reference()
    if classification:
        if np.any(matrix < 0) or not np.all(np.any(matrix > 0, axis=2)):
            return reference()
        if metric.metric == "log_loss":
            # Keep validation and warnings for malformed probability inputs in
            # the same backend as the reference selector.
            if matrix.max() > 1 or not np.allclose(matrix.sum(axis=2), 1, rtol=1e-8, atol=1e-8):
                return reference()
        elif matrix.max() > _FLOAT.max / int(iterations) / 2:
            return reference()

    direction = 1 if metric.maximize else -1
    duplicates = _duplicates(matrix)
    if losses is None:
        native_scores = {i: metric.score(matrix[i]) for i in dict.fromkeys(duplicates)}
        individual = np.asarray([native_scores[i] for i in duplicates])
    else:
        try:
            cached = np.asarray(losses, dtype=float)
        except (TypeError, ValueError):
            return reference()
        if cached.shape != (len(matrix),) or not np.isfinite(cached).all():
            return reference()
        # Duplicate predictions share a deterministic validation score. A
        # disagreement is evidence that cached losses cannot be used here.
        if not np.array_equal(cached, cached[duplicates]):
            return reference()
        individual = 1 - cached if metric.maximize else cached
    individual = direction * individual
    if not np.isfinite(individual).all():
        return reference()

    ranked = np.argsort(-individual, kind="stable")[:max_candidates]
    best = individual[ranked[0]]
    threshold = best * (0.95 if best > 0 else 1.05)
    initial_size = min(5, max(1, iterations // 2), int((individual[ranked] >= threshold).sum()))
    path = ranked[:initial_size].tolist()
    total = matrix[path].sum(axis=0)

    def score(averaged):
        if classification:
            averaged /= averaged.sum(axis=1, keepdims=True)
        value = direction * metric.score(averaged)
        return value if np.isfinite(value) else -np.inf

    best_value = score(total / initial_size)
    best_size = initial_size
    if initial_size < iterations:
        # Keep every original identity for the initial group and cap. After
        # initialization only the highest-ranked member of each duplicate can win.
        positions = {}
        for index in ranked.tolist():
            positions.setdefault(duplicates[index], index)
        representatives = list(positions.values())
        library = matrix[representatives]
        counts = np.zeros(len(library))
        count_positions = {key: position for position, key in enumerate(positions)}
        for index in path:
            counts[count_positions[duplicates[index]]] += 1

        if metric.metric == "roc_auc":
            candidates = _auc_candidates(library, folds)
        elif metric.metric == "log_loss":
            candidates = _log_candidates(library, folds)
        else:
            candidates = _rmse_candidates(library, folds, int(iterations))
        if candidates is None:
            return reference()

        for size in range(initial_size + 1, iterations + 1):
            next_position, next_value = 0, -np.inf
            for position in candidates(total, size, counts):
                value = score((total + matrix[representatives[position]]) / size)
                if value > next_value:
                    next_position, next_value = position, value
            chosen = representatives[next_position]
            path.append(chosen)
            total += matrix[chosen]
            counts[next_position] += 1
            if next_value > best_value:
                best_value, best_size = next_value, size

    if not np.isfinite(best_value):
        raise ValueError("no ensemble prefix has a finite score")
    counts = Counter(path[:best_size])
    return SelectionResult(
        indices=tuple(counts),
        weights=tuple(count / best_size for count in counts.values()),
        score=direction * best_value,
        trajectory=tuple(path),
        best_size=best_size,
    )
