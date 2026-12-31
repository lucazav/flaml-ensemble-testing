"""Small examples isolating coverage, cost and shortlist-size decisions."""

from copy import deepcopy

import numpy as np
import pytest

from benchmarks.adaptive.archive import check_probe, controls, read_tables, replay, selected
from benchmarks.adaptive.select import build, prices


def select_toy(arm, score, *, costs=None, hard=None):
    n = len(score)
    times = np.cumsum([1.0] * n if costs is None else costs)
    base = np.array([0.5, 0.5])
    return build(
        arm,
        np.asarray(score, dtype=float),
        base,
        base if hard is None else np.array(hard),
        np.array([0.5, 0.3, 0.2] + [0.0] * (n - 3)),
        list(range(n)),
        times,
    )


def test_novel_gain_beats_redundant_improvement():
    score = [[1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.3, 0.5], [0.4, 0.4]]
    ids, s = select_toy("adaptive", score)
    assert ids == [0, 1, 2, 4] and s["reason"] == "target"
    alt, other = select_toy("same_size", score)
    assert alt == [0, 1, 2, 3] and s["path"] == other["path"]
    assert other["actual"] < s["actual"]


def test_row_emphasis_and_cost_change_first_extra_pick():
    score = [[0.0, 0.0]] * 3 + [[0.6, 0.0], [0.0, 0.5]]
    assert select_toy("uniform", score, hard=[0.0, 1.0])[1]["path"][3] == 3
    assert select_toy("adaptive", score, hard=[0.0, 1.0])[1]["path"][3] == 4
    costs = [100, 1, 1, 4, 1]
    assert select_toy("adaptive", score, costs=costs)[1]["path"][3] == 4
    assert select_toy("no_cost", score, costs=costs)[1]["path"][3] == 3
    assert prices([100, 101, 102, 106, 107])[0] == 2


def test_coverage_stopping_and_fill_to_fixed_size():
    score = [[0.0, 0.0]] * 9
    assert select_toy("adaptive", score)[0] == [0, 1, 2]
    assert select_toy("fixed5", score)[0] == [0, 1, 2, 3, 4]
    assert select_toy("fixed5", score[:3])[0] == [0, 1, 2]
    with pytest.raises(ValueError, match="clocks"):
        prices([1, 1, 2])


def test_capacity_limit():
    n = 14
    indices, detail = build(
        "adaptive",
        np.eye(n),
        np.ones(n) / n,
        np.ones(n) / n,
        np.ones(n) / n,
        list(range(n)),
        np.arange(1, n + 1),
    )
    assert indices == list(range(10))
    assert detail["reason"] == "cap"


def test_first_archived_task_replays_and_rejects_modified_decisions():
    table = next(read_tables())
    old = next(controls())
    counts = replay(table, old)
    assert 0 < counts["overlapping_fits"] <= counts["new_fits"]
    assert counts["probes"] >= 30 and len(list(selected(table))) == 60
    record = table["records"][0]
    src = old["records"][0]
    p = record["probes"]["adaptive"]["15"]
    for field in ("shortlist", "repeat", "weights", "search", "post", "seconds", "screen"):
        copy = deepcopy(p)
        if field in ("shortlist", "weights"):
            copy[field].pop()
        elif field == "screen":
            copy[field]["reason"] = "invalid"
        else:
            copy[field] += 1
        with pytest.raises(ValueError):
            check_probe("adaptive", 15, copy, record, src)
