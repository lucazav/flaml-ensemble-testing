"""Allocate measured prefixes using elapsed times only, including repeated validation and final fits."""

from itertools import product
from math import fsum

GOAL = 0.008


def gap(a, b):
    return max(a, b) / min(a, b) - 1


def best_choice(curves, budgets):
    """Minimize the total time discrepancy, preferring balanced individual cases within tolerance."""
    total = fsum(budgets)
    options = [
        [(n, v[0], abs(v[0] - t), abs(v[0] - t) / t) for n, v in sorted(c.items())]
        for c, t in zip(curves, budgets, strict=True)
    ]

    def objective(items):
        cost = sum(e[1] for e in items)
        deviation = gap(cost, total)
        imbalance = sum(e[2] for e in items) / total + 0.12 * max(e[3] for e in items)
        return max(0.0, deviation - GOAL), imbalance + 0.2 * deviation, deviation

    return [e[0] for e in min(product(*options), key=objective)]


def schedule(budgets, costs, probe, *, blend=False):
    """Probe only integral trial counts. Each clock is (total, selection, post)."""
    if len(budgets) != 6 or len(costs) != 6 or min(budgets) <= 0 or min(map(len, costs)) < 15:
        raise ValueError("Missing or invalid timing inputs")
    curves = [{} for _ in budgets]

    def add(i, n):
        clock = probe(i, n)
        if n in curves[i] or not (3 <= n <= len(costs[i])) or min(clock) < 0 or not clock[0] > 0:
            raise ValueError("Invalid clock")
        curves[i][n] = clock

    def propose(i, target, step=0, start=15):
        curve = curves[i]
        options = [n for n in range(3, len(costs[i]) + 1) if n not in curve and (n - start) * step >= 0]
        if not options:
            return None
        ref = min(curve, key=lambda n: abs(curve[n][0] - target))
        _, selection, post = curve[ref]

        def estimate(n):
            sel = selection * (min(15, n) / min(15, ref)) ** 0.8 * (min(50, n) / min(50, ref)) ** 0.85
            # The projection guides the next measurement only.
            return costs[i][n - 1] + sel + post * (n / ref) ** (0.36 if blend else 0.22)

        n = min(options, key=lambda j: abs(estimate(j) - target))
        return n, estimate(n)

    for i in range(6):
        add(i, 15)
    for i, t in enumerate(budgets):
        current = curves[i][15][0]
        if gap(t, current) < (0.075 if blend else 0.04):
            continue
        direction = 1 if t > current else -1
        proposal = propose(i, t, direction)
        if proposal:
            add(i, proposal[0])

    for _ in range(24):
        chosen = best_choice(curves, budgets)
        actual = [c[n][0] for c, n in zip(curves, chosen, strict=True)]
        residual = fsum(budgets) - fsum(actual)
        worst = max(abs(a - t) / t for a, t in zip(actual, budgets, strict=True))
        good = gap(fsum(budgets), fsum(actual)) <= GOAL
        if good and (worst <= 0.30 or sum(map(len, curves)) >= 17):
            break
        options = []
        for i, (a, t, used) in enumerate(zip(actual, budgets, chosen, strict=True)):
            if len(curves[i]) >= 6:
                continue
            if good:
                if abs(a - t) / t <= 0.30 or len(curves[i]) >= 4:
                    continue
                need = t
            else:
                need = max(0.50 * t, min(1.50 * t, a + residual))
                if (need - a) * residual <= 0:
                    continue
            sign = 1 if need > a else -1
            candidate = propose(i, need, sign, used)
            if candidate is None:
                continue
            n, pred = candidate
            improvement = (abs(residual) - abs(residual - (pred - a))) / fsum(budgets)
            balance = (abs(t - a) - abs(t - pred)) / fsum(budgets)
            priority = improvement + 0.30 * balance - 0.003 * len(curves[i])
            options.append((-priority, i, n))
        if not options:
            break
        _, i, n = min(options)
        add(i, n)
    return best_choice(curves, budgets)
