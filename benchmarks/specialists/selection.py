"""Vectorized Caruana selection and isolated changes to the combination rule."""

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax
from scipy.stats import rankdata
from sklearn.model_selection import KFold, StratifiedKFold

from .regions import choose_partition


def values(p, y, metric):
    """Project each candidate to the entries needed for this particular loss."""
    if metric == "rmse":
        return p
    if metric == "roc_auc":
        return p[:, :, 1]
    return p[:, np.arange(len(y)), y]


def scores(p, y, metric, blocks=None):
    """Return scores oriented so larger is better, matching FLAML fold aggregation."""
    if blocks and len(blocks) > 1:
        indices = np.cumsum([0, *blocks])
        return np.mean([scores(p[:, a:b], y[a:b], metric) for a, b in itertools.pairwise(indices)], axis=0)
    if metric == "rmse":
        return -np.sqrt(np.mean(np.square(p - y), axis=1))
    if metric == "log_loss":
        eps = np.finfo(float).eps
        return np.log(np.clip(p, eps, 1 - eps)).mean(axis=1)
    positives = y == 1
    n = positives.sum()
    if not 0 < n < len(y):
        raise ValueError("Both classes are required for AUC")
    return (rankdata(p, axis=1)[:, positives].sum(axis=1) - n * (n + 1) / 2) / (n * (len(y) - n))


def greedy(pred, y, metric, steps, blocks=None):
    """Evaluate every possible next member together, preserving stable ties."""
    p = values(pred, y, metric)
    # Match the order of the probability arithmetic in the reference selector.
    # This matters on binary tasks with many tied risk scores.
    negative = pred[:, :, 0] if metric == "roc_auc" else None
    mass = pred.sum(axis=2) if metric == "log_loss" else None
    individual = scores(p, y, metric, blocks)
    order = np.argsort(-individual, kind="stable")[:50]
    best = individual[order[0]]
    threshold = best * (0.95 if best > 0 else 1.05)
    group = min(5, max(1, steps // 2), int((individual[order] >= threshold).sum()))
    path = list(order[:group])
    total = p[path].sum(axis=0)
    denominator = mass[path].sum(axis=0) if mass is not None else group
    if negative is not None:
        neg_sum = negative[path].sum(axis=0)
        first = total / group
        first /= first + neg_sum / group
    else:
        first = total / denominator
    best_value = scores(first[None, :], y, metric, blocks)[0]
    best_size = group
    for count in range(group + 1, steps + 1):
        possible = total + p[order]
        if negative is not None:
            possible /= count
            possible /= possible + (neg_sum + negative[order]) / count
        elif mass is not None:
            possible /= denominator + mass[order]
        else:
            possible /= count
        combined = scores(possible, y, metric, blocks)
        index = combined.argmax()
        chosen = order[index]
        total += p[chosen]
        if negative is not None:
            neg_sum += negative[chosen]
        if mass is not None:
            denominator += mass[chosen]
        path.append(chosen)
        if combined[index] > best_value:
            best_value, best_size = combined[index], count
    return np.bincount(path[:best_size], minlength=len(pred)) / best_size


def temperature_library(pred, y):
    """Cross-fit one scalar temperature per trial on the internal predictions."""
    grid = np.array([1.0, 0.8, 1.25, 0.6, 1.67, 2.5])
    logits = np.log(np.clip(pred, 1e-12, 1))
    losses = []
    for t in grid:
        actual = softmax(logits / t, axis=2)[:, np.arange(len(y)), y]
        losses.append(-np.log(actual))
    losses = np.asarray(losses)
    totals = losses.sum(axis=2)
    deployment = grid[totals.argmin(axis=0)]
    heldout = np.empty_like(pred)
    for _, valid in KFold(3, shuffle=True, random_state=701).split(y):
        fit_loss = totals - losses[:, :, valid].sum(axis=2)
        tau = grid[fit_loss.argmin(axis=0)]
        heldout[:, valid] = softmax(logits[:, valid] / tau[:, None, None], axis=2)
    return np.concatenate([pred, heldout]), np.r_[np.ones(len(pred)), deployment]


def refine(weights, pred, y, metric, blocks):
    """Optimize only members with positive mass, with a final true-metric check."""
    support = np.flatnonzero(weights)
    if len(support) < 2:
        return weights
    p = values(pred[support], y, metric)
    if metric == "roc_auc":
        rng = np.random.default_rng(701)
        pos = np.flatnonzero(y == 1)
        neg = np.flatnonzero(y == 0)
        if len(pos) * len(neg) <= 4096:
            pairs = p[:, np.repeat(pos, len(neg))] - p[:, np.tile(neg, len(pos))]
        else:
            pairs = p[:, rng.choice(pos, 4096)] - p[:, rng.choice(neg, 4096)]
        pairs *= 8
    scale = max(float(np.var(y)), 1e-12)

    def loss(w):
        if metric == "rmse":
            diff = w @ p - y
            return diff @ diff / (len(y) * scale), 2 * (p @ diff) / (len(y) * scale)
        if metric == "log_loss":
            prob = np.maximum(w @ p, 1e-14)
            return -np.log(prob).mean(), -(p @ (1 / prob)) / len(y)
        diff = w @ pairs
        return np.logaddexp(0.0, -diff).mean(), -(pairs @ expit(-diff)) / len(diff)

    initial = weights[support]
    result = minimize(
        loss,
        initial,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(initial),
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)},
        options={"maxiter": 50, "ftol": 1e-9},
    )
    if not result.success or not np.isfinite(result.x).all():
        return weights
    solution = np.maximum(result.x, 0)
    solution[solution < 1e-7] = 0
    solution /= solution.sum()
    old, new = scores(np.stack([initial, solution]) @ p, y, metric, blocks)
    if new <= old + 1e-12:
        return weights
    updated = np.zeros_like(weights)
    updated[support] = solution
    return updated


def shares(pred, y, right, metric, steps):
    """Estimate how much the out-of-sample residuals support a regional correction."""
    split = (KFold if metric == "rmse" else StratifiedKFold)(3, shuffle=True, random_state=701)
    contribution = np.zeros((2, 2))
    for train, validate in split.split(y, y):
        global_w = greedy(pred[:, train], y[train], metric, steps)
        for side in (0, 1):
            fit = train[right[train] == side]
            test = validate[right[validate] == side]
            if not len(test) or (metric == "roc_auc" and len(np.unique(y[fit])) < 2):
                continue
            local = greedy(pred[:, fit], y[fit], metric, steps)
            p = pred[:, test].reshape(len(pred), -1)
            truth = y[test] if metric == "rmse" else np.eye(pred.shape[2])[y[test]].ravel()
            change = (local - global_w) @ p
            contribution[side] += [(truth - global_w @ p) @ change, change @ change]
    count = np.bincount(right.astype(int), minlength=2)
    fraction = contribution[:, 0] / np.maximum(contribution[:, 1], 1e-12)
    return np.clip(fraction, 0.0, 1.0) * count / (count + 100)


@dataclass
class Combination:
    slots: np.ndarray
    temps: np.ndarray
    weights: np.ndarray
    split: tuple | None = None
    alpha: tuple = ()
    static_partition: tuple | None = None

    @property
    def members(self):
        return np.unique(self.slots[self.weights.sum(axis=0) > 0])

    def predict(self, predictions, x):
        used = np.flatnonzero(self.weights.sum(axis=0) > 0)
        parts = []
        for i in used:
            p = predictions[self.slots[i]]
            if self.temps[i] != 1:
                p = softmax(np.log(np.clip(p, 1e-12, 1)) / self.temps[i], axis=1)
            parts.append(p)
        outputs = np.tensordot(self.weights[:, used], np.stack(parts), axes=(1, 0))
        if self.split is None:
            out = outputs[0]
        else:
            name, cut, _ = self.split
            side = (x[name].to_numpy() > cut).astype(int)
            out = outputs[side, np.arange(len(x))]
        return out if out.ndim == 1 else out / out.sum(axis=1, keepdims=True)


def fit(lib, n, metric, recipe):
    """The selector receives internal predictions, features and targets only."""
    slots = np.argsort(lib["losses"][:n], kind="stable")[:50]
    steps = min(15, n)
    pred, y, blocks = lib["validation"][slots], lib["y"], lib["blocks"]
    temps = np.ones(len(slots))
    if "F" in recipe and metric != "rmse":
        pred, temps = temperature_library(pred, y)
        slots = np.tile(slots, 2)
    weight = greedy(pred, y, metric, steps, blocks)
    if "G" in recipe:
        weight = refine(weight, pred, y, metric, blocks)
    if "D" in recipe or "E" in recipe:
        classes = None if metric == "rmse" else np.arange(pred.shape[2])
        split = choose_partition(lib["x"], pred, y, classes, metric)
        if split:
            name, cut, _ = split
            right = lib["x"][name].to_numpy() > cut
            local = np.stack([greedy(pred[:, mask], y[mask], metric, steps) for mask in (~right, right)])
            if "D" in recipe:
                weight = (weight + np.array([1 - right.mean(), right.mean()]) @ local) / 2
                return Combination(slots, temps, weight[None, :], static_partition=split)
            else:
                alpha = shares(pred, y, right, metric, steps)
                weights = (1 - alpha[:, None]) * weight + alpha[:, None] * local
                return Combination(slots, temps, weights, split, tuple(alpha))
    return Combination(slots, temps, weight[None, :])
