"""Reconstruct selected fits from measured times with no score-dependent choices."""

from copy import deepcopy

import pytest

from benchmarks.study69.archive import reconstruct
from benchmarks.study69.collect import CASES, arms
from benchmarks.study69.schedule import Clock, gap, match


def toy_archive():
    info = {"d1": {"metric": "roc_auc"}}
    probes = []
    plans = []
    anchors = [0.4, 0.5, 0.5, 0.45, 0.56, 0.59]
    for arm in arms("roc_auc"):

        def new(i, n, method=arm):
            fold, seed = CASES[i]
            factor = 1.0 if method == "stack" else 0.62
            seconds = factor * anchors[i] * n / 15
            row = {
                "key": "d1",
                "arm": method,
                "fold": fold,
                "seed": seed,
                "score": 0.95,
                "trials": n,
                "seconds": seconds,
                "search": 0.6 * seconds,
                "selection": 0.1 * seconds,
                "post": 0.3 * seconds,
            }
            probes.append(row)
            return Clock.from_row(row)

        initial = [new(i, 15) for i in range(6)]
        if arm == "stack":
            continue
        limits, extras = match(arm, anchors, initial, new)
        actual = [
            next(
                r["seconds"]
                for r in probes
                if (r["fold"], r["seed"], r["arm"], r["trials"]) == (*case, arm, n)
            )
            for case, n in zip(CASES, limits, strict=True)
        ]
        plans.append(
            {
                "key": "d1",
                "arm": arm,
                "trials": list(limits),
                "probes": extras,
                "spread": gap(sum(actual), sum(anchors)),
                "budgets": anchors,
                "seconds": actual,
            }
        )
    return probes, plans, info


def test_reconstruction_uses_elapsed_durations_only():
    probes, plans, info = toy_archive()
    first = reconstruct(probes, plans, info)
    for i, r in enumerate(probes):
        r["score"] = 1 - i / len(probes)
    second = reconstruct(probes[::-1], plans[::-1], info)
    assert len(first) == len(second) == 120
    assert [r["trials"] for r in first] == [r["trials"] for r in second]
    assert [r["score"] for r in first] != [r["score"] for r in second]


@pytest.mark.parametrize("damage", ["extra", "duplicate", "allocation", "order", "coverage", "elapsed"])
def test_reconstruction_rejects_broken_timing_evidence(damage):
    probes, plans, info = toy_archive()
    if damage == "extra":
        probes.append(probes[0] | {"trials": 77})
    elif damage == "duplicate":
        probes.append(deepcopy(probes[-1]))
    elif damage == "allocation":
        plans[0]["trials"][0] += 1
    elif damage == "order":
        plans[-1]["probes"].reverse()
    elif damage == "coverage":
        plans.pop()
    elif damage == "elapsed":
        plans[-1]["seconds"][0] += 0.001
    with pytest.raises(ValueError):
        reconstruct(probes, plans, info)


def test_subgroups_use_fixed_warning_status_and_respect_budget_filter(tmp_path):
    from benchmarks.study69.archive import write_csv
    from benchmarks.study69.subgroups import subgroups

    base = {
        "regime": "trials",
        "complete": "True",
        "key": "m01",
        "metric": "log_loss",
        "arm": "scaled",
        "comparator": "stack",
        "practical_sign": 1,
        "arm_seconds_sum": 1.0,
        "comparator_seconds_sum": 1.0,
        "comparator_warnings_sum": 1,
        "matched_time": "",
    }
    timed = base | {
        "regime": "time",
        "arm": "bootstrap",
        "matched_time": "True",
        "comparator_warnings_sum": 0,
    }
    write_csv(tmp_path / "datasets.csv", [base, timed, timed | {"key": "m02", "matched_time": "False"}])
    rows = list(subgroups(tmp_path, {"m01"}))
    assert {r["group"] for r in rows} == {"additional_nine", "native_warning"}
    assert all(r["wins"] == r["datasets"] == 1 for r in rows)
    assert all(r["pooled_time_within_2pct"] is True for r in rows if r["regime"] == "time")
