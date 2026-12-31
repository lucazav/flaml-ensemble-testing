"""Fold-preserving resampling of saved validation predictions."""

from collections import Counter
from numbers import Integral

import numpy as np

from ._capture import Fold, ValidationMetric


def _check_inputs(metric, repeats):
    if isinstance(repeats, bool) or not isinstance(repeats, Integral) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if not metric.folds or any(len(fold.target) == 0 for fold in metric.folds):
        raise ValueError("bootstrap requires nonempty recorded validation folds")
    for fold in metric.folds:
        if fold.weight is None:
            continue
        weight = np.asarray(fold.weight)
        if (
            weight.shape != (len(fold.target),)
            or not np.isfinite(weight).all()
            or (weight < 0).any()
            or not (weight > 0).any()
        ):
            raise ValueError("each validation fold needs finite nonnegative weights and positive row mass")
    return sum(len(fold.target) for fold in metric.folds)


def _fold_draws(metric, repeats, seed):
    rng = np.random.default_rng(seed)
    offsets = np.cumsum([0, *(len(fold.target) for fold in metric.folds)])
    strata = []
    for fold in metric.folds:
        if metric.classes is None:
            strata.append([np.arange(len(fold.target))])
        else:
            strata.append([np.flatnonzero(fold.target == label) for label in np.unique(fold.target)])

    for _ in range(repeats):
        sampled, excluded = [], []
        for groups, start, end in zip(strata, offsets[:-1], offsets[1:]):
            rows = np.empty(end - start, dtype=int)
            for group in groups:
                rows[group] = rng.choice(group, size=len(group), replace=True)
            held_out = np.ones(end - start, dtype=bool)
            held_out[rows] = False
            sampled.append(rows)
            excluded.append(np.flatnonzero(held_out))
        yield sampled, excluded, offsets


def _slice_folds(metric, indices, offsets):
    pieces = []
    for fold, rows in zip(metric.folds, indices):
        if not len(rows):
            return None, None, "empty_fold"
        targets = fold.target[rows]
        weight = None if fold.weight is None else fold.weight[rows]
        informative = np.ones(len(rows), dtype=bool) if weight is None else weight > 0
        if not informative.any():
            return None, None, "zero_weight_fold"
        if metric.metric in {"roc_auc", "ap"} and len(np.unique(targets[informative])) < 2:
            return None, None, "missing_binary_class"
        if metric.metric == "r2" and len(np.unique(rows[informative])) < 2:
            return None, None, "too_few_distinct_rows"
        pieces.append(Fold(targets, weight, None if fold.index is None else fold.index[rows]))
    sliced = ValidationMetric(metric.metric, metric.classes, len(pieces))
    sliced.folds = pieces
    absolute = np.concatenate([rows + start for rows, start in zip(indices, offsets[:-1])])
    return sliced, absolute, None


def _finite_score(metric, predictions):
    try:
        score = metric.score(predictions)
    except (ValueError, FloatingPointError):
        return None
    return float(score) if np.isfinite(score) else None


def _validated_weights(weights, candidates):
    weights = np.asarray(weights, dtype=float)
    if (
        weights.shape != (candidates,)
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or not np.isclose(weights.sum(), 1.0, rtol=0.0, atol=1e-8)
    ):
        raise ValueError("selector must return one finite nonnegative weight per candidate with unit mass")
    return weights / weights.sum()


def _vote_prediction(matrix, weights):
    active = weights > 0
    prediction = np.tensordot(weights[active], matrix[active], axes=1)
    if not np.isfinite(prediction).all():
        return None
    if matrix.ndim == 3:
        total = prediction.sum(axis=1, keepdims=True)
        if (prediction < 0).any() or not np.isfinite(total).all() or (total <= 0).any():
            return None
        prediction /= total
    return prediction


def _summary(metric, in_bag_scores, oob_scores, coverage, scored_coverage, skipped, oob_skipped):
    valid = [score for score in oob_scores if score is not None]
    coverage_by_fold = []
    offset = 0
    for fold in metric.folds:
        size = len(fold.target)
        rows = slice(offset, offset + size)
        coverage_by_fold.append(
            {
                "rows": size,
                "excluded_rows": int(coverage[rows].sum()),
                "scored_rows": int(scored_coverage[rows].sum()),
            }
        )
        offset += size
    return {
        "repeats": len(oob_scores),
        "valid_repeats": sum(score is not None for score in in_bag_scores),
        "in_bag_scores": in_bag_scores,
        "skipped_repeats": dict(skipped),
        "valid_oob_repeats": len(valid),
        "oob_scores": oob_scores,
        "oob_mean_score": float(np.mean(valid)) if valid else None,
        "oob_coverage": float(coverage.mean()),
        "scored_oob_coverage": float(scored_coverage.mean()),
        "oob_coverage_by_fold": coverage_by_fold,
        "skipped_oob_repeats": dict(oob_skipped),
    }


def _bootstrap(predictions, metric, repeats, seed, choose, predict):
    rows = predictions.shape[1]
    coverage = np.zeros(rows, dtype=bool)
    scored_coverage = np.zeros(rows, dtype=bool)
    skipped, oob_skipped = Counter(), Counter()
    choices, in_bag_scores, oob_scores = [], [], []
    for sampled, excluded, offsets in _fold_draws(metric, repeats, seed):
        in_bag, fit_rows, reason = _slice_folds(metric, sampled, offsets)
        choice = score = held_out_score = None
        if reason is None:
            choice, score, reason = choose(predictions[:, fit_rows], in_bag)
        if reason is not None:
            skipped[reason] += 1
        else:
            choices.append(choice)
            for start, fold_rows in zip(offsets[:-1], excluded):
                coverage[start + fold_rows] = True
            out_of_bag, eval_rows, oob_reason = _slice_folds(metric, excluded, offsets)
            if oob_reason is None:
                held_out = predict(predictions[:, eval_rows], choice)
                if held_out is not None:
                    held_out_score = _finite_score(out_of_bag, held_out)
                if held_out_score is None:
                    oob_reason = "invalid_oob_score"
            if oob_reason is None:
                scored_coverage[eval_rows] = True
            else:
                oob_skipped[oob_reason] += 1
        in_bag_scores.append(score)
        oob_scores.append(held_out_score)
    return choices, _summary(
        metric, in_bag_scores, oob_scores, coverage, scored_coverage, skipped, oob_skipped
    )


def bootstrap_weights(predictions, metric, *, repeats, seed, selector):
    """Average a selector's full-length weights over paired, within-fold draws.

    Out-of-bag scores require a scorable excluded sample in every fold. If no
    in-bag draw succeeds, run the selector on the full library and say so in
    the diagnostics. In that case resampling statistics are unavailable.
    """
    rows = _check_inputs(metric, repeats)
    matrix = np.asarray(predictions, dtype=float)
    classification = metric.classes is not None
    if (
        matrix.ndim != (3 if classification else 2)
        or not all(matrix.shape)
        or matrix.shape[1] != rows
        or (classification and matrix.shape[2] != len(metric.classes))
    ):
        raise ValueError("prediction axes must match the candidates, validation rows and recorded classes")
    valid = np.array([np.isfinite(prediction).all() for prediction in matrix])
    if classification:
        for index in np.flatnonzero(valid):
            prediction = matrix[index]
            masses = prediction.sum(axis=1)
            valid[index] = (prediction >= 0).all() and np.isfinite(masses).all() and (masses > 0).all()
    if not valid.all():
        # A draw that omits an invalid row must not revive its candidate.
        matrix = matrix.copy()
        matrix[~valid] = np.nan

    def choose(sample, scorer):
        try:
            weights = selector(sample, scorer)
        except (ValueError, FloatingPointError):
            return None, None, "selector_failed"
        weights = _validated_weights(weights, len(sample))
        prediction = _vote_prediction(sample, weights)
        score = None if prediction is None else _finite_score(scorer, prediction)
        return (None, None, "invalid_in_bag_score") if score is None else (weights, score, None)

    choices, diagnostics = _bootstrap(matrix, metric, repeats, seed, choose, _vote_prediction)
    if choices:
        sampled_weights = np.stack(choices)
        mean = sampled_weights.mean(axis=0)
        weights = mean / mean.sum()
        diagnostics["inclusion_frequencies"] = (sampled_weights > 0).mean(axis=0).tolist()
        diagnostics["weight_std"] = sampled_weights.std(axis=0).tolist()
        diagnostics["fallback"] = None
    else:
        weights, _, reason = choose(matrix, metric)
        if reason is not None:
            raise ValueError(f"bootstrap found no valid draws and full-library selection failed ({reason})")
        diagnostics["inclusion_frequencies"] = [None] * len(matrix)
        diagnostics["weight_std"] = [None] * len(matrix)
        diagnostics["fallback"] = "no_valid_bootstrap_draws"
    prediction = _vote_prediction(matrix, weights)
    diagnostics["score"] = None if prediction is None else _finite_score(metric, prediction)
    return weights, diagnostics


def bootstrap_selection_bias(single, vote, stack, metric, *, repeats, seed):
    """Estimate procedure-selection optimism conditional on supplied predictions.

    Each array must have genuinely held-out predictions for the same rows and
    folds, with classes in the recorded order. In each draw select a procedure
    using sampled rows, then score that procedure on excluded rows. This uses
    the supplied library and does not account for any earlier model search.
    """
    rows = _check_inputs(metric, repeats)
    names = ("single", "vote", "stack")
    expected = (rows,) if metric.classes is None else (rows, len(metric.classes))
    arrays = [np.asarray(prediction, dtype=float) for prediction in (single, vote, stack)]
    if any(prediction.shape != expected or not np.isfinite(prediction).all() for prediction in arrays):
        raise ValueError("all three procedure predictions must be finite and aligned to the validation folds")
    if metric.classes is not None and any(
        (prediction < 0).any() or not (prediction > 0).any(axis=1).all() for prediction in arrays
    ):
        raise ValueError("procedure probabilities must be nonnegative and have positive row mass")
    matrix = np.stack(arrays)

    def choose(sample, scorer):
        scores = [_finite_score(scorer, prediction) for prediction in sample]
        if any(score is None for score in scores):
            return None, None, "invalid_procedure_score"
        rank = max if scorer.maximize else min
        best = rank(range(len(scores)), key=scores.__getitem__)
        return best, scores[best], None

    apparent, apparent_score, reason = choose(matrix, metric)
    if reason is not None:
        raise ValueError("all three procedures need finite apparent validation scores")
    choices, diagnostics = _bootstrap(matrix, metric, repeats, seed, choose, lambda sample, i: sample[i])
    diagnostics["apparent_scores"] = dict(zip(names, (_finite_score(metric, array) for array in arrays)))
    diagnostics["apparent_procedure"] = names[apparent]
    diagnostics["apparent_score"] = apparent_score
    counts = Counter(choices)
    diagnostics["selection_counts"] = {name: counts[index] for index, name in enumerate(names)}
    oob = diagnostics["oob_mean_score"]
    difference = None if oob is None else oob - apparent_score
    diagnostics["oob_minus_apparent"] = difference
    diagnostics["optimism"] = None if difference is None else (-difference if metric.maximize else difference)
    return diagnostics
