"""Audit and scoring tests with hand-constructed task means."""

import numpy as np
import pandas as pd
import pytest

from benchmarks import independent_report as report
from benchmarks.independent_audit import check_observation
from benchmarks.independent_sources import signature


def records():
    rows = []
    for task, metric, a, b in [
        ("b01", "roc_auc", 0.9, 0.902),
        ("m01", "log_loss", 0.1, 0.099),
        ("r01", "rmse", 100, 103),
    ]:
        for fold in range(10):
            for seed in (42, 137, 2026):
                for arm, score in (("A", a), ("C", b)):
                    rows.append(
                        {
                            "key": task,
                            "metric": metric,
                            "name": task,
                            "fold": fold,
                            "seed": seed,
                            "arm": arm,
                            "score": score,
                            "seconds": 1.0,
                            "trials": 15,
                            "status": "ok",
                            "prior_score": 0.5,
                        }
                    )
    return pd.DataFrame(rows)


def test_task_means_precede_practical_margins_and_timing_filter():
    raw = records()
    raw.loc[(raw.key == "r01") & (raw.arm == "C"), "seconds"] = 1.06
    tasks = report.aggregate(raw)
    result = report.compare(tasks, "C", "A", timed=True)
    assert result["wtl"] == "1/1/1"
    assert result["large"] == "0/3/0"
    assert result["matched_wtl"] == "1/1/0"
    assert not result["matched"]
    assert result["matched_tasks"] == 2
    assert result["tasks"] == 3
    assert report.compare(tasks, "C", "A", timed=False)["matched_wtl"] == "1/1/1"


def test_incomplete_block_never_silently_scores_on_survivors():
    raw = records()
    raw.loc[1, ["status", "score"]] = ["failed", np.nan]
    raw.loc[61, ["status", "score"]] = ["infeasible", np.nan]
    result = report.compare(report.aggregate(raw), "C", "A", timed=True)
    assert result["tasks"] == 1
    assert result["wtl"] == "0/0/1"
    assert result["sensitivity_wtl"] == "0/0/2"


def test_holm_is_step_down_and_monotone():
    assert report.holm([0.04, 0.01, 0.025, 0.5]) == pytest.approx([0.08, 0.04, 0.075, 0.5])


def test_rule_selects_by_metric_even_if_another_arm_has_a_higher_score():
    raw = records().query('arm=="A"')
    raw = pd.concat([raw.assign(arm="E", score=0.6), raw.assign(arm="F", score=0.7)])
    rule = report.rule(raw)
    assert rule.loc[rule.metric == "rmse", "score"].eq(0.7).all()
    assert rule.loc[rule.metric != "rmse", "score"].eq(0.6).all()
    assert set(rule.arm) == {"H"} and len(rule) == 90


def test_hidden_pilot_cost_is_rejected():
    choice = {"choice": "three", "seconds": 3.6, "trials": 216}
    row = {
        "arm": "I",
        "procedure": "E",
        "level": "n15",
        "status": "ok",
        "seconds": 1.1,
        "pilot_seconds": 0,
        "pilot_trials": 6,
    }
    with pytest.raises(ValueError, match="advisor charge"):
        check_observation(row, choice)


def test_full_budget_diagnostic_uses_chosen_model_and_adds_selection():
    raw = records().query('arm=="A"').assign(model_trials=15, model_seconds=1.0)
    choices = {
        k: [{"status": "ok", "choice": "single", "seconds": 2.0, "trials": 216}] * 10
        for k in raw.key.unique()
    }
    diagnostic = report.full_budget(raw, choices)
    assert diagnostic.seconds.eq(3.0).all()
    assert diagnostic.trials.eq(231).all()
    assert len(diagnostic) == 90
    for mode in [True, False]:
        r = report.compare(report.aggregate(pd.concat([raw, diagnostic])), "U", "A", timed=mode)
        assert r["tasks"] == 3 and r["matched_tasks"] == 0 and not r["matched"]


def test_allowance_misses_separate_minimum_search_and_exhaustion():
    raw = (
        records()
        .query('arm=="A"')
        .head(4)
        .assign(arm="I", model_trials=[6, 300, 6, 0], target=[1.0, 1.5, 0.9, 0.9], nominal=1.0)
    )
    raw.loc[raw.index[-1], "status"] = "infeasible"
    r = report.allowance_checks(raw)["I"]
    assert r["floor"] == 2 and r["ceiling"] == 1 and r["floor_over"] == 1
    assert r["over"] == 1 and r["over_seconds"] == pytest.approx(0.1)
    assert r["under"] == 1 and r["outside_5pct"] == 0


def test_distribution_screen_ignores_row_order_names_and_column_order():
    X = pd.DataFrame({"n": [1.0, 2.0, 3.0], "type": ["Red", "Green", "Blue"]})
    reordered = X.iloc[::-1, ::-1].copy()
    reordered.columns = ["a", "b"]
    reordered["a"] = reordered.a.str.lower().astype("category")
    reordered["b"] = reordered.b.astype(int)
    assert signature(X) == signature(reordered)
    reordered.loc[0, "b"] = 4
    assert signature(X) != signature(reordered)


def test_smaller_time_subset_produces_its_own_ranks():
    tasks = report.aggregate(records())
    base = tasks[tasks.arm == "A"]
    scores = pd.concat([base.assign(arm=arm) for arm in "ABCDEFGHI"])
    assert report.ranks(scores)["mean"] == dict.fromkeys("ABCDEFGHI", 5.0)
    scores.loc[(scores.key == "b01") & (scores.arm == "I"), "score"] = np.nan
    assert report.ranks(scores)["complete"] == 2


def test_cost_comparison_keeps_only_practical_ties_and_budget_change_is_paired():
    t = report.aggregate(records().assign(ms_1=1.0, ms_100=2.0, ms_1000=3.0, model_bytes=100))
    d = t[t.arm == "A"].assign(arm="D")
    g = t[t.arm == "C"].assign(arm="G", ms_1=0.5)
    result = report.tie_cost(pd.concat([d, g]))
    assert result["tasks"] == 1 and result["ms_1"] == 0.5
    short = t.assign(arm=t.arm.map({"A": "C", "C": "H"}))
    long = short[short.key != "m01"].copy()
    long.loc[long.arm == "H", "score"] = [0.9, 95.0]
    change = report.budget_change(short, long)
    assert change["tasks"] == 2
    assert change["t2"] == "1/0/1" and change["t8"] == "1/1/0"
