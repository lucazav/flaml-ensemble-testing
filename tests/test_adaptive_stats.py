import csv
import subprocess
import sys

import pytest

from benchmarks.adaptive import ARMS, CASES, NEW, stats
from benchmarks.shortlist import stats as shortlist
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


def test_adaptive_pairs_preserve_margins_and_match_actual_competitors():
    rows = _runs("a", "roc_auc", {"adaptive": ((0.798, 0.808, 0.798), (1.1, 1)), "fixed5": (0.8, 1)})
    rows += _runs(
        "b",
        "log_loss",
        {"adaptive": (0.494, 1.04), "fixed5": (0.5, 0.96), "vote5": (0.5, 1)},
        panel="confirm",
    )
    rows += _runs("c", "rmse", {"adaptive": (0.99, 5), "fixed5": (1, 5)})
    rows += _runs("d", "rmse", {"fixed5": (1, 1), "adaptive": (0.1, 1)})[:-1]
    summary = stats.summarize(rows)

    contrast = {"regime": "time", "arm": "adaptive", "comparator": "fixed5"}
    complete = _one(summary.comparisons, **contrast, scope="all", cohort="all_time")
    matched = _one(summary.comparisons, **contrast, scope="all", cohort="matched_time")
    confirm = _one(summary.comparisons, **contrast, scope="confirm:log_loss", cohort="all_time")
    assert (complete["eligible_tasks"], complete["observed_tasks"], complete["complete_tasks"]) == (105, 4, 3)
    assert (complete["wins"], complete["ties"], complete["losses"]) == (2, 1, 0)
    assert complete["net_win_rate_ci95_low"] == complete["net_win_rate_ci95_high"] == pytest.approx(2 / 3)
    assert (matched["wins"], matched["ties"], matched["losses"]) == (1, 1, 0)
    assert matched["time_qualified_coverage"] == pytest.approx(2 / 105)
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
    assert _one(summary.datasets, regime="time", arm="adaptive", comparator="vote5", key="b")["matched_time"]
    reverse = _one(summary.datasets, regime="time", arm="fixed5", comparator="adaptive", key="b")
    assert reverse["practical_sign"] == -1
    assert c["margin_units"] == 1 and c["practical_sign"] == 0
    assert not d["complete"] and (d["arm_cases"], d["comparator_cases"]) == (5, 6)
    assert _one(summary.seeds, **contrast, key="a", seed=42)["practical_sign"] == -1
    resource = _one(summary.resources, regime="time", arm="adaptive", scope="confirm")
    assert (resource["fits"], resource["trials_sum"], resource["members_mean"]) == (6, 90, 3)
    assert resource["repeat_sum"] == pytest.approx(0.624)


def test_all_ordered_comparisons_and_ten_holm_tests():
    controls = ("single", "fast", "stack", "repeated", "vote5")
    arms = {"adaptive": (0.805, 1), **{arm: (0.8, 1) for arm in controls}}
    rows = [row for i in range(10) for row in _runs(f"task{i}", "roc_auc", arms, regime="trials")]
    rows += _runs("time_sample", "roc_auc", {"adaptive": (0.8, 1), "vote5": (0.8, 1)})
    summary = stats.summarize(rows)

    contrasts = {(row["arm"], row["comparator"]) for row in summary.comparisons}
    assert len(contrasts) == 110
    assert contrasts == {(arm, other) for arm in NEW for other in ARMS if arm != other}
    family = [row for row in summary.comparisons if row["primary"]]
    assert len(family) == 10
    assert {(row["regime"], row["arm"], row["comparator"]) for row in family} == {
        (regime, "adaptive", control) for regime in stats.REGIMES for control in controls
    }
    for row in family:
        assert row["holm_family_size"] == 10 and row["scope"] == "all"
        assert not row["directional_improvement"]
        if row["regime"] == "trials":
            assert row["wilcoxon_p"] == pytest.approx(2 / 2**10)
            assert row["holm_p"] == pytest.approx(10 * 2 / 2**10)
        elif row["comparator"] == "vote5":
            assert row["wilcoxon_p"] == row["holm_p"] == 1
        else:
            assert row["wilcoxon_p"] is row["holm_p"] is None
    assert all(
        row["wilcoxon_p"] is row["holm_p"] is None for row in summary.comparisons if not row["primary"]
    )


def test_directional_claim_requires_complete_panel_and_both_timing_gates():
    controls = {"stack": (0.5, 1), "vote5": (0.5, 1.03), "repeated": (0.5, 1.06)}
    rows = []
    for panel, counts in stats.PANEL_COUNTS.items():
        for metric, count in counts.items():
            arms = {"adaptive": (0.6 if metric == "roc_auc" else 0.4, 1), **controls}
            for number in range(count):
                rows.extend(_runs(f"{panel}-{metric}-{number}", metric, arms, panel=panel))
    summary = stats.summarize(rows)
    selectors = {"regime": "time", "arm": "adaptive", "scope": "all", "cohort": "matched_time"}
    stack = _one(summary.comparisons, **selectors, comparator="stack")
    vote5 = _one(summary.comparisons, **selectors, comparator="vote5")
    repeated = _one(summary.comparisons, **selectors, comparator="repeated")

    assert stack["complete_panel"] and stack["overall_time_matched"] and stack["directional_improvement"]
    assert vote5["complete_panel"] and vote5["time_qualified_coverage"] == 1
    assert vote5["pooled_time_spread"] == pytest.approx(0.03)
    assert not vote5["overall_time_matched"] and not vote5["directional_improvement"]
    assert repeated["complete_panel"] and repeated["time_qualified_coverage"] == 0
    assert not repeated["overall_time_matched"] and not repeated["directional_improvement"]


def test_cli_reports_match_shortlist_schema_and_keep_its_arms_unchanged(tmp_path):
    rows = _runs("a", "roc_auc", {"adaptive": (0.81, 1), "vote5": (0.8, 1)})
    path = tmp_path / "runs.csv"
    out = tmp_path / "cli"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=weights.RUN_FIELDS)
        writer.writeheader()
        writer.writerows(reversed(rows))
    subprocess.run(
        [sys.executable, "-m", "benchmarks.adaptive.stats", "--runs", str(path), "--out", str(out)],
        check=True,
    )
    direct = tmp_path / "direct"
    stats.write_reports(rows, direct)
    old_dir = tmp_path / "shortlist"
    shortlist.write_reports(_runs("a", "roc_auc", {"top5": (0.81, 1), "vote5": (0.8, 1)}), old_dir)
    for file in ("datasets.csv", "comparisons.csv", "resources.csv", "seeds.csv"):
        actual = (out / file).read_bytes()
        assert actual == (direct / file).read_bytes()
        assert actual.splitlines()[0] == (old_dir / file).read_bytes().splitlines()[0]
    with pytest.raises(ValueError, match="Duplicate selected run"):
        stats._group_runs([*rows, rows[0]])
    with pytest.raises(ValueError, match="Unexpected regime, arm, panel or metric"):
        shortlist._group_runs(rows)
