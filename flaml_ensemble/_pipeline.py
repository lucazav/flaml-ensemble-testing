"""Combine optional selection stages while keeping the reference trajectory auditable."""

from dataclasses import replace

import numpy as np

from .selection import select_ensemble


def _base(predictions, metric, options, iterations, cap, losses=None, diagnostics=None):
    if options.accelerated:
        from ._fast import select_fast

        return select_fast(
            predictions,
            metric,
            iterations=iterations,
            max_candidates=cap,
            losses=losses,
            diagnostics=diagnostics,
        )
    return select_ensemble(
        predictions,
        metric.score,
        maximize=metric.maximize,
        iterations=iterations,
        max_candidates=cap,
        classification=metric.classes is not None,
    )


def _dense(result, size):
    weights = np.zeros(size)
    weights[list(result.indices)] = result.weights
    return weights


def _check_weights(weights, size):
    weights = np.asarray(weights, dtype=float)
    if (
        weights.shape != (size,)
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or not np.isclose(weights.sum(), 1, rtol=0, atol=1e-8)
    ):
        raise ValueError("The selection stage produced invalid vote weights.")
    return weights


def _configuration_groups(pool):
    """Match the effective learner and configuration used for shared full fits."""
    return [
        next(j for j, t in enumerate(pool) if t.learner == trial.learner and t.config == trial.config)
        for trial in pool
    ]


def _score_deployed(metric, predictions, indices, weights, gate, frames):
    active = predictions[list(indices)]
    if gate is not None:
        output = gate.validation_prediction(active, frames)
    else:
        scaled = weights / weights.max()
        normalized = scaled / scaled.sum()
        output = sum(w * p for w, p in zip(normalized, active, strict=True))
        if metric.classes is not None:
            output /= output.sum(axis=1, keepdims=True)
    return float(metric.score(output))


def select_vote(pool, metric, *, options, iterations, cap, seed, training_x):
    """Return a SelectionResult, a conditional gate if accepted and compact diagnostics."""
    predictions = np.stack([t.predictions for t in pool])
    diagnostics = {
        "candidate_trial_ids": [t.trial_id for t in pool],
        "selector": "accelerated" if options.accelerated else "reference",
    }
    base = _base(predictions, metric, options, iterations, cap, [t.loss for t in pool], diagnostics)
    diagnostics["base_score"] = float(base.score)
    correct = options.corrective and metric.metric in ("log_loss", "rmse")
    if options.corrective and not correct:
        diagnostics["corrective"] = {"applied": False, "reason": "requires log_loss or rmse"}
    if not (correct or options.bootstrap_repeats or options.cost_policy or options.conditional):
        return base, None, diagnostics

    def build(pred, scorer, original=None):
        if correct:
            from ._corrective import corrective_weights

            weights, details = corrective_weights(pred, scorer, iterations=iterations, max_candidates=cap)
            if original is not None:
                diagnostics["corrective"] = details
            return _check_weights(weights, len(pred))
        exact = original or _base(pred, scorer, options, iterations, cap)
        return _dense(exact, len(pred))

    weights = build(predictions, metric, base)
    if options.bootstrap_repeats:
        from ._bootstrap import bootstrap_weights

        weights, diagnostics["bootstrap"] = bootstrap_weights(
            predictions, metric, repeats=options.bootstrap_repeats, seed=seed, selector=build
        )
        weights = _check_weights(weights, len(pool))
    if options.cost_policy is not None:
        from ._cost import choose_cost

        weights, diagnostics["cost"] = choose_cost(
            predictions,
            metric,
            base=base,
            weights=weights,
            profiles=[t.profile for t in pool],
            groups=_configuration_groups(pool),
            policy=options.cost_policy,
        )
        weights = _check_weights(weights, len(pool))

    # Additional stages can introduce new members. Keep the original voting
    # order for existing members and append new ones in library order.
    order = dict.fromkeys((*base.indices, *range(len(pool))))
    indices = tuple(int(i) for i in order if weights[i] > 0)
    active = weights[list(indices)]
    gate = None
    if options.conditional:
        from ._conditional import fit_gate

        gate, diagnostics["conditional"] = fit_gate(
            predictions[list(indices)],
            metric,
            active,
            metric.features,
            training_x,
            penalty=options.conditional_penalty,
            seed=seed,
        )
    score = _score_deployed(metric, predictions, indices, active, gate, metric.features)
    if not np.isfinite(score):
        raise ValueError("The final vote has a nonfinite validation score.")
    result = replace(base, indices=indices, weights=tuple(map(float, active)), score=score)
    return result, gate, diagnostics
