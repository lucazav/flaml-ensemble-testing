"""Duration-only selection and its boundary cases."""

from itertools import product

import pytest

from benchmarks.study69.schedule import Clock, best_choice, gap, match


def clock(t):
    return Clock(t, 0.6 * t, 0.3 * t, 0.1 * t)


@pytest.mark.parametrize("scale", [0.35, 0.6, 1, 1.15, 2.4])
def test_match_hits_the_six_case_target_and_records_unique_probes(scale):
    targets = [0.35, 0.36, 0.51, 0.42, 0.44, 0.37]
    chosen = {}

    def train(i, n):
        assert 3 <= n <= 96 and n != 15 and (i, n) not in chosen
        t = targets[i] * scale * (n / 15) ** 1.1
        chosen[i, n] = t
        return clock(t)

    limits, probes = match("fast", targets, [clock(scale * t) for t in targets], train)
    total = sum(chosen.get((i, n), targets[i] * scale) for i, n in enumerate(limits))
    assert gap(total, sum(targets)) < 0.02
    assert len(probes) == len(chosen) <= 18
    assert probes == [list(k) for k in chosen]


def test_best_choice_avoids_excessive_case_imbalance_inside_target():
    curves = [{12: clock(0.5), 14: clock(0.998)}, {16: clock(1.5), 15: clock(1.0)}]
    assert best_choice(curves, [1.0, 1.0]) == (14, 15)
    for combination in product(*(c.keys() for c in curves)):
        assert sum(c[n].seconds for c, n in zip(curves, combination, strict=True)) > 0


@pytest.mark.parametrize("scale,limit", [(0.01, 96), (20, 3)])
def test_infeasible_targets_remain_visible(scale, limit):
    times = [1.0] * 6
    limits, _ = match("cost", times, [clock(scale)] * 6, lambda _, n: clock(scale * n / 15))
    assert limits == (limit,) * 6
    assert gap(sum(n / 15 * scale for n in limits), sum(times)) > 0.05


def test_replay_does_not_consume_unavailable_scores():
    times = [1.0] * 6

    def fail(*args):
        pytest.fail("Anchor should not request a fit")

    assert match("stack", times, [clock(1.0)] * 6, fail) == ((15,) * 6, [])
    with pytest.raises(ValueError):
        match("fast", times[:-1], [clock(1.0)] * 6, fail)
