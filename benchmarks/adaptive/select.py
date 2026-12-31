"""Reserve a pilot core, then choose configurations covering different validation errors."""

import numpy as np

from ..study105.selection import select
from . import NEW
from .errors import gains

CORE = 3
CAP = 10
TARGET = 0.90
TOL = 1e-12


def prices(times):
    """Estimate relative cost from the available prefix, discounting initial preparation."""
    costs = np.diff(np.asarray(times, dtype=float), prepend=0.0)
    if len(costs) < CORE or not np.isfinite(costs).all() or costs.min() <= 0:
        raise ValueError("Invalid trial clocks")
    # Round-robin search proposes the same learner every third trial.
    costs[0] = np.median(costs[3::3] if len(costs) > 3 else costs[1:])
    return np.sqrt(np.clip(costs / np.median(costs), 0.25, 4.0))


def order(pilot, losses):
    return sorted(range(len(pilot)), key=lambda i: (-pilot[i], losses[i], i))


def extend(rank, path, marginal, price):
    scores = np.asarray(marginal, dtype=float) / price
    if len(scores) != len(rank) or not np.isfinite(scores).all() or scores.min() < 0:
        raise ValueError("Invalid incremental coverage")
    remaining = [i for i in rank if i not in path]
    best = max(scores[remaining])
    return next(i for i in remaining if scores[i] >= best - TOL)


def stop(arm, n, size, initial, possible, current):
    if arm == "fixed5":
        return "fixed" if size >= min(5, n) else None
    if possible - initial <= TOL:
        return "no_gain"
    if current - initial >= TARGET * (possible - initial) - TOL:
        return "target"
    if size == n:
        return "exhausted"
    return "cap" if size >= CAP else None


def build(arm, score, base, hard, pilot, losses, times):
    """Return original positions and a replayable certificate for all marginal choices."""
    if arm not in NEW:
        raise ValueError("Unknown selector")
    n = len(pilot)
    if n < CORE or n != len(losses) or n != len(times) or score.shape != (n, len(base)):
        raise ValueError("Inconsistent search prefix")
    rank = order(pilot, losses)
    path = rank[:CORE]
    row_weights = base if arm == "uniform" else 0.5 * (base + hard)
    price = np.ones(n) if arm == "no_cost" else prices(times)
    covered = score[path].max(axis=0)
    possible = float(score.max(axis=0) @ row_weights)
    initial = current = float(covered @ row_weights)
    steps = []
    while not (reason := stop(arm, n, len(path), initial, possible, current)):
        marginal = np.maximum(0.0, score - covered) @ row_weights
        trial = extend(rank, path, marginal, price)
        steps.append(marginal.tolist())
        path.append(trial)
        covered = np.maximum(covered, score[trial])
        current += float(marginal[trial])
    indices = sorted(rank[: len(path)] if arm == "same_size" else path)
    actual = score[indices].max(axis=0)
    return indices, {
        "pilot": np.asarray(pilot).tolist(),
        "path": path,
        "initial": initial,
        "possible": possible,
        "steps": steps,
        "reason": reason,
        "covered": current,
        "actual": float(actual @ row_weights),
        "hard_coverage": float(actual @ hard),
        "base_coverage": float(actual @ base),
    }


def shortlist(arm, metric, block, times):
    """Receive only a validation block and the clocks through that trial."""
    pilot, _ = select("fast", metric, [block])
    score, base, hard, details = gains(metric, block, pilot)
    indices, screen = build(arm, score, base, hard, pilot, block[2], times)
    return indices, screen | {"errors": details}
