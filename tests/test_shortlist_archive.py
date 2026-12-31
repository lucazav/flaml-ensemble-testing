"""Integrity checks for the new timing evidence and its comparison with the earlier vote."""

from copy import deepcopy

import pytest

from benchmarks.shortlist.archive import check_probe, controls, read_tables, replay, selected
from benchmarks.shortlist.diagnostics import summarize


@pytest.fixture
def example():
    return next(read_tables()), next(controls())


def test_complete_task_matches_cost_only_allocation(example):
    table, old = example
    counts = replay(table, old)
    assert counts["probes"] >= 30
    assert 0 < counts["overlapping_fits"] <= counts["new_fits"]
    assert len(list(selected(table))) == 60
    for r in table["records"]:
        on = r["probes"]["top5"]["15"]
        off = r["probes"]["screen5"]["15"]
        assert on["shortlist"] == off["shortlist"]
        assert on["repeat"] > 0 and off["repeat"] == 0


@pytest.mark.parametrize("arm", ["top3", "top5", "top8", "screen5", "vote5"])
def test_probe_rejects_modified_membership_and_missing_cost(example, arm):
    table, old = example
    r = table["records"][0]
    src = old["records"][0]
    original = r["probes"][arm]["15"]
    for field in ("shortlist", "repeat", "weights", "search", "post", "seconds"):
        p = deepcopy(original)
        if field in ("shortlist", "weights"):
            p[field].pop()
        else:
            p[field] += 1
        with pytest.raises(ValueError):
            check_probe(arm, 15, p, r, src)


def test_separate_conditional_counts():
    sample = [
        {
            "arm": "top5",
            "metric": "rmse",
            "missed_members": miss,
            "missed_weight": miss * 0.4,
            "largest_weight_member_kept": True,
            "identical_predictions": not miss,
            "practical_sign": -miss,
        }
        for miss in (0, 1)
    ]
    groups = {r["subset"]: r for r in summarize(sample) if r["scope"] == "all" and r["arm"] == "top5"}
    assert groups["all"]["mean_missed_weight"] == 0.2
    assert groups["excluded"]["losses"] == 1
    assert groups["retained"]["ties"] == 1


def test_tied_largest_weights_are_all_eligible():
    from benchmarks.shortlist.diagnostics import diagnostic

    table = {"key": "t", "metric": "roc_auc", "name": "Example"}
    record = {
        "job": ["t", 0, 42],
        "losses": [0.1, 0.2] + [0.9] * 13,
        "probes": {"top5": {"15": {"shortlist": [1]}}},
    }
    prior = {"job": record["job"], "probes": {"repeated": {"15": {"weights": [[0, 0.5], [1, 0.5]]}}}}
    rows = {("t", 0, 42, arm): {"score": 0.9, "predictions": "abc"} for arm in ("top5", "repeated")}
    entry = diagnostic(table, table, record, prior, "top5", rows)
    assert entry["largest_weight_member_kept"]
    assert entry["missed_weight"] == 0.5
