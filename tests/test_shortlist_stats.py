import csv
import subprocess
import sys

import pytest

from benchmarks.shortlist import ARMS, CASES, NEW, stats
from benchmarks.study105 import stats as weights


def _runs(key, metric, arms, *, panel="study69", regime="time"):
    rows = []
    for arm, (score, seconds) in arms.items():
        for fold, seed in CASES:
            elapsed = seconds[int(fold == 5)] if isinstance(seconds, tuple) else seconds
            rows.append(
                {
                    "regime": regime,
                    "panel": panel,
                    "key": key,
                    "name": f"Dataset {key}",
                    "metric": metric,
                    "arm": arm,
                    "fold": fold,
                    "seed": seed,
                    "score": score[stats.SEEDS.index(seed)] if isinstance(score, tuple) else score,
                    "seconds": elapsed,
                    "trials": 15,
                    "members": 3,
                    "search": elapsed * 0.6,
                    "selection": elapsed * 0.2,
                    "post": elapsed * 0.1,
                    "repeat": elapsed * 0.1,
                }
            )
    return rows


def _one(table, **fields):
    rows = [row for row in table if all(row[field] == value for field, value in fields.items())]
    assert len(rows) == 1, fields
    return rows[0]


def test_shortlist_pairs_preserve_margins_and_match_actual_competitors():
    rows = _runs("a", "roc_auc", {"top5": ((0.798, 0.808, 0.798), (1.1, 1)), "screen5": (0.8, 1)})
    rows += _runs(
        "b", "log_loss", {"top5": (0.494, 1.04), "screen5": (0.5, 0.96), "stack": (0.5, 1)}, panel="confirm"
    )
    rows += _runs("c", "rmse", {"top5": (0.99, 5), "screen5": (1, 5)})
    rows += _runs("d", "rmse", {"screen5": (1, 1), "top5": (0.1, 1)})[:-1]
    summary = stats.summarize(rows)

    contrast = {"regime": "time", "arm": "top5", "comparator": "screen5"}
    complete = _one(summary.comparisons, **contrast, scope="all", cohort="all_time")
    matched = _one(summary.comparisons, **contrast, scope="all", cohort="matched_time")
    confirm = _one(summary.comparisons, **contrast, scope="confirm:log_loss", cohort="all_time")
    assert (complete["eligible_tasks"], complete["observed_tasks"], complete["complete_tasks"]) == (105, 4, 3)
    assert (complete["wins"], complete["ties"], complete["losses"]) == (2, 1, 0)
    assert complete["net_win_rate_ci95_low"] == complete["net_win_rate_ci95_high"] == pytest.approx(2 / 3)
    assert (matched["wins"], matched["ties"], matched["losses"]) == (1, 1, 0)
    assert matched["time_qualified_coverage"] == pytest.approx(2 / 105)
    assert matched["matched_coverage_among_complete"] == pytest.approx(2 / 3)
    assert matched["seed_reversal_tasks"] == 1
    assert matched["seed_137_wins"] == 1
    assert matched["pooled_time_within_2pct"]
    assert not matched["complete_panel"] and not matched["overall_time_matched"]
    assert confirm["eligible_tasks"] == 27 and confirm["matched_tasks"] == 0
    assert confirm["mean_improvement"] == pytest.approx(0.006)

    a = _one(summary.datasets, **contrast, key="a")
    b = _one(summary.datasets, **contrast, key="b")
    c = _one(summary.datasets, **contrast, key="c")
    d = _one(summary.datasets, **contrast, key="d")
    assert a["matched_time"] and a["cases_within_5pct"] == 3
    assert b["practical_sign"] == 1 and not b["matched_time"]
    assert _one(summary.datasets, regime="time", arm="top5", comparator="stack", key="b")["matched_time"]
    assert (
        _one(summary.datasets, regime="time", arm="screen5", comparator="top5", key="b")["practical_sign"]
        == -1
    )
    assert c["margin_units"] == 1 and c["practical_sign"] == 0
    assert not d["complete"] and (d["arm_cases"], d["comparator_cases"]) == (5, 6)
    assert _one(summary.seeds, **contrast, key="a", seed=42)["practical_sign"] == -1
    resource = _one(summary.resources, regime="time", arm="top5", scope="confirm")
    assert (resource["fits"], resource["trials_sum"], resource["members_mean"]) == (6, 90, 3)
    assert resource["repeat_sum"] == pytest.approx(0.624)


def test_all_ordered_comparisons_and_ten_holm_tests():
    controls = ("single", "original", "fast", "stack", "repeated")
    arms = {"top5": (0.805, 1), **{arm: (0.8, 1) for arm in controls}}
    rows = [row for i in range(8) for row in _runs(f"task{i}", "roc_auc", arms, regime="trials")]
    rows += _runs("time_sample", "roc_auc", {"top5": (0.8, 1), "stack": (0.8, 1)})
    summary = stats.summarize(rows)

    contrasts = {(row["arm"], row["comparator"]) for row in summary.comparisons}
    assert len(contrasts) == 85
    assert contrasts == {(arm, other) for arm in NEW for other in ARMS if arm != other}
    family = [row for row in summary.comparisons if row["primary"]]
    assert len(family) == 10
    assert {(row["regime"], row["arm"], row["comparator"]) for row in family} == {
        (regime, "top5", control) for regime in stats.REGIMES for control in controls
    }
    for row in family:
        assert row["holm_family_size"] == 10
        assert row["scope"] == "all"
        assert not row["directional_improvement"]
        if row["regime"] == "trials":
            assert row["wilcoxon_p"] == pytest.approx(2 / 2**8)
            assert row["holm_p"] == pytest.approx(10 * 2 / 2**8)
        elif row["comparator"] == "stack":
            assert row["wilcoxon_p"] == row["holm_p"] == 1
        else:
            assert row["wilcoxon_p"] is row["holm_p"] is None
    assert all(
        row["wilcoxon_p"] is row["holm_p"] is None for row in summary.comparisons if not row["primary"]
    )


def test_directional_claim_requires_complete_panel_and_both_timing_gates():
    controls = {"stack": (0.5, 1), "repeated": (0.5, 1.03), "fast": (0.5, 1.06)}
    rows = []
    for panel, counts in stats.PANEL_COUNTS.items():
        for metric, count in counts.items():
            arms = {"top5": (0.6 if metric == "roc_auc" else 0.4, 1), **controls}
            for number in range(count):
                rows.extend(_runs(f"{panel}-{metric}-{number}", metric, arms, panel=panel))
    summary = stats.summarize(rows)
    selectors = {"regime": "time", "arm": "top5", "scope": "all", "cohort": "matched_time"}
    stack = _one(summary.comparisons, **selectors, comparator="stack")
    repeated = _one(summary.comparisons, **selectors, comparator="repeated")
    fast = _one(summary.comparisons, **selectors, comparator="fast")

    assert stack["complete_panel"] and stack["overall_time_matched"] and stack["directional_improvement"]
    assert repeated["complete_panel"] and repeated["time_qualified_coverage"] == 1
    assert repeated["pooled_time_spread"] == pytest.approx(0.03)
    assert not repeated["overall_time_matched"] and not repeated["directional_improvement"]
    assert fast["complete_panel"] and fast["time_qualified_coverage"] == 0
    assert not fast["overall_time_matched"] and not fast["directional_improvement"]


def test_cli_reports_and_rejects_duplicate_selected_rows(tmp_path):
    rows = _runs("a", "roc_auc", {"top5": (0.81, 1), "vote5": (0.8, 1)})
    path = tmp_path / "runs.csv"
    out = tmp_path / "cli"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=weights.RUN_FIELDS)
        writer.writeheader()
        writer.writerows(reversed(rows))
    subprocess.run(
        [sys.executable, "-m", "benchmarks.shortlist.stats", "--runs", str(path), "--out", str(out)],
        check=True,
    )
    direct = tmp_path / "direct"
    stats.write_reports(rows, direct)
    for file in ("datasets.csv", "comparisons.csv", "resources.csv", "seeds.csv"):
        assert (out / file).read_bytes() == (direct / file).read_bytes()
    with pytest.raises(ValueError, match="Duplicate selected run"):
        stats._group_runs([*rows, rows[0]])
    with pytest.raises(ValueError, match="Unexpected regime, arm, panel or metric"):
        weights._group_runs(rows)
