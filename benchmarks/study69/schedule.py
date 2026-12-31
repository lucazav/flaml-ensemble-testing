"""Allocate complete, measured fits without reading any predictive scores.

Blocks are independent, so scheduling the blocks on workers in a different
order cannot change the matching rule. An offline audit can replay every
duration-based choice, including the decision to request a new fit.
"""

import gc
import json
import sys
from dataclasses import dataclass
from itertools import product
from math import fsum

from . import collect

# With python -m the worker pool inherits the panel and checkpoint root
# from the entry module. Reimporting collect would give a fresh empty panel.
_entry = sys.modules.get("__main__")
if getattr(getattr(_entry, "__spec__", None), "name", None) == collect.__name__:
    collect = _entry

MIN_TRIALS = 3
MAX_TRIALS = 96
TARGET = 0.008
MAX_EXTRA = 18


@dataclass(frozen=True)
class Clock:
    seconds: float
    search: float
    selection: float
    post: float

    @classmethod
    def from_row(cls, row):
        return cls(*(row[k] for k in ("seconds", "search", "selection", "post")))


def gap(a, b):
    return max(a, b) / min(a, b) - 1


def best_choice(curves, budgets):
    """Minimize the total time gap, then control individual deviations in the target band."""
    total = sum(budgets)
    options = [
        [(n, v.seconds, abs(v.seconds - t), abs(v.seconds - t) / t) for n, v in sorted(c.items())]
        for c, t in zip(curves, budgets, strict=True)
    ]

    def priority(items):
        cost = sum(p[1] for p in items)
        deviation = gap(cost, total)
        # Within the target band, prefer a more even allocation over a tiny
        # additional reduction in total error. Sorting on trials settles ties.
        imbalance = sum(p[2] for p in items) / total + 0.12 * max(p[3] for p in items)
        return (max(0, deviation - TARGET), imbalance + 0.2 * deviation, deviation)

    return tuple(p[0] for p in min(product(*options), key=priority))


def _project(arm, anchor, count, candidate):
    """A proposal heuristic. Only actual elapsed seconds are charged."""
    ratio = candidate / count
    length = min(15, candidate) / min(15, count)
    width = min(50, candidate) / min(50, count)
    exponent = 0.32 if arm == "scaled" else 0.45
    return (
        anchor.search * ratio + anchor.selection * length**0.8 * width**0.85 + anchor.post * ratio**exponent
    )


def propose(arm, curve, target):
    """Use the nearest measured fit and recalibrate with each new clock."""
    n = min(curve, key=lambda m: (abs(curve[m].seconds - target), m))
    clock = curve[n]
    step = 1 if target > clock.seconds else -1
    end = MAX_TRIALS + 1 if step > 0 else MIN_TRIALS - 1
    allowed = [m for m in range(n + step, end, step) if m not in curve]
    if not allowed:
        return None
    return min(allowed, key=lambda m: abs(_project(arm, clock, n, m) - target))


def match(arm, budgets, initial, measure):
    """Resolve the block using only numeric clocks and integer trial limits."""
    if len(initial) != 6 or len(budgets) != 6 or min(budgets) <= 0:
        raise ValueError("Expected six paired positive durations")
    curves = [{15: t} for t in initial]
    probes = []
    total = fsum(budgets)
    if arm == "stack":
        return (15,) * 6, probes

    def add(i, n):
        if n in curves[i]:
            raise RuntimeError("Repeating a candidate is not allowed")
        clock = measure(i, n)
        if not isinstance(clock, Clock) or not clock.seconds > 0:
            raise ValueError("A positive measured clock is required")
        curves[i][n] = clock
        probes.append([i, n])

    # The first wave aims to bracket the target. Leave close cases alone.
    direction = total - fsum(c.seconds for c in initial)
    for i, t in enumerate(budgets):
        diff = t - initial[i].seconds
        if abs(diff) < 0.085 * t or (diff * direction < 0 and abs(diff) < 0.16 * t):
            continue
        factor = 1.055 if diff > 0 else 0.945
        n = propose(arm, curves[i], factor * t)
        if n is not None:
            add(i, n)

    for _ in range(MAX_EXTRA - len(probes)):
        selected = best_choice(curves, budgets)
        actual = [c[n].seconds for c, n in zip(curves, selected, strict=True)]
        residual = total - sum(actual)
        relative = [abs(t - a) / t for t, a in zip(budgets, actual, strict=True)]
        matched = gap(sum(actual), total) <= TARGET
        if matched and (max(relative) <= 0.30 or len(probes) >= 10):
            break
        candidates = []
        for i, (curve, t, a) in enumerate(zip(curves, budgets, actual, strict=True)):
            if len(curve) >= 6:
                continue
            # Allocate a residual preferentially to cases that need the change
            # anyway. Avoid large case imbalances when one trial is expensive.
            if matched:
                if relative[i] <= 0.30 or len(curve) >= 4:
                    continue
                need = t
            else:
                need = max(0.65 * t, min(1.35 * t, a + residual))
                if (need - a) * residual <= 0:
                    continue
            n = propose(arm, curve, need)
            if n is None:
                continue
            nearest = min(curve, key=lambda m: (abs(curve[m].seconds - need), m))
            predicted = _project(arm, curve[nearest], nearest, n)
            improvement = (abs(residual) - abs(residual - (predicted - a))) / total
            balance = (abs(t - a) - abs(t - predicted)) / total
            priority = improvement + 0.36 * balance - 0.003 * (len(curve) - 1)
            candidates.append((-priority, i, n))
        if not candidates:
            break
        _, i, n = min(candidates)
        add(i, n)
    return best_choice(curves, budgets), probes


def saved(key, fold, seed, arm, n):
    return json.loads(collect.path_for(key, fold, seed, arm, n).read_text())


def allocate(key, arm):
    """Generate an atomic schedule file. Checkpoints survive interrupted blocks."""
    budgets = [saved(key, *case, "stack", 15)["seconds"] for case in collect.CASES]
    initial = [Clock.from_row(saved(key, *case, arm, 15)) for case in collect.CASES]
    data = {}

    def one(i, n):
        fold, seed = collect.CASES[i]
        if fold not in data:
            data[fold] = collect.data_for(key, fold)
        return Clock.from_row(collect.measure((key, fold, seed, arm, n), data[fold]))

    schedule, probes = match(arm, budgets, initial, one)
    actual = [saved(key, *case, arm, n)["seconds"] for case, n in zip(collect.CASES, schedule, strict=True)]
    spread = gap(sum(actual), sum(budgets))
    plan = {
        "key": key,
        "arm": arm,
        "trials": schedule,
        "probes": probes,
        "spread": spread,
        "budgets": budgets,
        "seconds": actual,
    }
    path = collect.STORAGE / key / f"plan-{arm}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(plan, allow_nan=False))
    tmp.replace(path)
    gc.collect()
    return len(probes), round(spread, 5)
