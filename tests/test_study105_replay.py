"""Integrity checks for the timing and scoring stages of the 105-task study."""

import numpy as np
import pytest

from benchmarks.study105 import allocate, archive
from benchmarks.study105.schedule import gap, schedule
from benchmarks.study105.score import vote


@pytest.mark.parametrize("overhead", [1, 9, 19])
def test_time_allocator_uses_complete_measured_prefixes(overhead):
    expected = [10, 11, 12, 13, 14, 15]
    targets = [float(n + overhead) for n in expected]
    costs = [list(range(1, 26)) for _ in targets]
    measured = [set() for _ in targets]

    def probe(i, n):
        assert n not in measured[i]
        measured[i].add(n)
        return n + overhead, 1, overhead - 1

    counts = schedule(targets, costs, probe)
    assert gap(sum(targets), sum(counts) + 6 * overhead) <= 0.008
    assert all(15 in history and count in history for count, history in zip(counts, measured, strict=True))
    assert min(counts) >= 3


def test_time_allocator_rejects_missing_prefixes():
    with pytest.raises(ValueError, match="Missing"):
        schedule([1] * 6, [[0.5] * 14] * 6, lambda *_: (1, 0, 0))


@pytest.mark.parametrize("arm", ["single", "full", "stack", "blend"])
def test_accounting_uses_distinct_full_fits_and_one_search(monkeypatch, arm):
    # Three trial IDs, two distinct full-training configurations.
    lib = {
        "ids": ["a", "a", "b"],
        "refit": {"a": 1.0, "b": 2.0},
        "times": [1.0, 2.0, 3.0],
        "validation": np.ones((3, 4)),
        "y": np.ones(4),
        "losses": [0.0] * 3,
    }
    row = {"library": lib, "metric": "rmse", "job": ("rXX", 0, 42)}
    extra = {"times": [2.0, 4.0, 6.0], "blocks": [(lib["validation"], lib["y"], lib["losses"])] * 2}
    native = {"search": 4.0, "seconds": 9.0, "detail": {"learners": ["lgbm", "rf"]}, "warnings": 0}
    monkeypatch.setattr(allocate, "native", lambda *_: native)

    def fake_select(name, metric, blocks):
        assert len(blocks) == (3 if arm == "full" else 1)
        if name == "single":
            return np.array([1.0, 0.0, 0.0]), {"selected": "single", "single_trial": 0}
        return np.array([0.2, 0.3, 0.5]), {"selected": "optimization"}

    monkeypatch.setattr(allocate, "select", fake_select)
    result = allocate.measure(row, extra, arm, 3)
    assert result["search"] == (4 if arm == "stack" else 3)
    assert result["post"] == {"single": 1, "full": 3, "stack": 5, "blend": 8}[arm]
    assert result["members"] == {"single": 1, "full": 2, "stack": 2, "blend": 4}[arm]
    assert result["repeat"] == (6 if arm == "full" else 0)
    if arm != "stack":
        record = lib | {"repeat_times": extra["times"]}
        archive.check_probe(result, arm, 3, record)
        with pytest.raises(ValueError, match="Clock"):
            archive.check_probe(result | {"seconds": 1.0}, arm, 3, record)


def test_weighted_prediction_uses_trajectory_and_aligned_classes():
    lib = {"ids": ["a", "b"], "test_pred": {"a": np.array([[0.9, 0.1]]), "b": np.array([[0.3, 0.7]])}}
    probe = {
        "weights": [[0, 1 / 3], [1, 2 / 3]],
        "detail": {"selected": "greedy", "greedy": {"trajectory": [1, 0, 1, 0], "best_size": 3}},
    }
    np.testing.assert_allclose(vote(lib, probe), [[0.5, 0.5]])
    probe["detail"] = {"selected": "single", "single_trial": 0}
    np.testing.assert_array_equal(vote(lib, probe), lib["test_pred"]["a"])


def test_transitions_distinguish_recovery_and_new_loss():
    from benchmarks.study105 import ARMS, CASES
    from benchmarks.study105.transitions import transitions

    rows = []
    for key, base, candidate in (("x", 0.75, 0.8), ("y", 0.84, 0.76)):
        for regime in ("time", "trials"):
            for arm in ARMS:
                for fold, seed in CASES:
                    score = {"original": base, "single": 0.8}.get(arm, candidate)
                    rows.append(
                        {
                            "regime": regime,
                            "arm": arm,
                            "key": key,
                            "metric": "roc_auc",
                            "panel": "study69",
                            "name": key,
                            "fold": fold,
                            "seed": seed,
                            "score": score,
                            "seconds": 1.0,
                            "search": 1.0,
                            "selection": 0.0,
                            "post": 0.0,
                            "repeat": 0.0,
                            "members": 1,
                            "trials": 15,
                        }
                    )
    nonempty = {
        (r["regime"], r["original_vs_single"], r["arm_vs_single"]): r["datasets"]
        for r in transitions(rows)
        if r["scope"] == "all" and r["arm"] == "full" and r["datasets"]
    }
    assert nonempty == {
        (regime, before, after): 1
        for regime in ("time", "trials")
        for before, after in [("loss", "tie"), ("win", "loss")]
    }
