"""Screen candidates on the first holdout and run Caruana on the retained trials."""

import numpy as np

from flaml_ensemble._fast import select_fast

from ..study105.selection import (
    GREEDY_CANDIDATES,
    GREEDY_ITERATIONS,
    _fold_losses,
    _validation,
    select,
)

SHORTLIST_SIZES = {"top3": 3, "top5": 5, "top8": 8, "screen5": 5, "vote5": 5}


def _validate(metric, blocks):
    if metric not in ("roc_auc", "log_loss", "rmse"):
        raise ValueError(f"Unsupported study metric {metric!r}.")
    if len(blocks) not in (1, 3):
        raise ValueError("Selection requires one or three validation blocks.")
    return _validation(metric, blocks)


def shortlist(arm, metric, block):
    """Return original trial positions in ascending order after holdout screening."""
    if arm not in SHORTLIST_SIZES:
        raise ValueError(f"Unknown shortlist arm {arm!r}.")
    if arm == "vote5":
        weights, _ = select("fast", metric, [block])
        ranked = np.lexsort((np.asarray(block[2], dtype=float), -weights))
    else:
        _, _, losses = _validate(metric, [block])
        ranked = np.argsort(losses[0], kind="stable")
    return sorted(ranked[: SHORTLIST_SIZES[arm]].tolist())


def choose(metric, blocks, indices, *, iterations=GREEDY_ITERATIONS):
    """Return dense shortlist weights and validation diagnostics in trial coordinates.

    The prediction and loss arrays in each block already follow the given
    order of original trial indices. The pick budget applies to the whole
    search and can exceed the shortlist size because candidates can repeat.
    """
    matrices, scorer, losses = _validate(metric, blocks)
    original = np.asarray(indices)
    if (
        original.shape != (len(matrices[0]),)
        or original.dtype.kind not in "iu"
        or np.any(original < 0)
        or len(np.unique(original)) != len(original)
    ):
        raise ValueError("Supply one distinct original trial index per retained candidate.")
    matrix = matrices[0] if len(matrices) == 1 else np.concatenate(matrices, axis=1)
    result = select_fast(
        matrix,
        scorer,
        iterations=iterations,
        max_candidates=GREEDY_CANDIDATES,
        losses=losses.mean(axis=0),
    )
    weights = np.zeros(len(original))
    weights[list(result.indices)] = result.weights
    return weights, {
        "selected": "greedy",
        "greedy": {"trajectory": original[list(result.trajectory)].tolist(), "best_size": result.best_size},
        "validation_loss": float(_fold_losses(scorer, matrices, weights).mean()),
    }
