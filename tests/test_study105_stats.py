import csv
import subprocess
import sys

import pytest

from benchmarks.study105 import stats


def _runs(key, metric, arms, *, panel="study69", regime="time"):
    rows = []
    for arm, (score, seconds) in arms.items():
        for fold, seed in stats.CASES:
            elapsed = seconds[fold == 5] if isinstance(seconds, tuple) else seconds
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
                    "members": 1 if arm == "single" else 3,
                    "search": elapsed * 0.6,
                    "selection": elapsed * 0.2,
                    "post": elapsed * 0.15,
                    "repeat": elapsed * 0.05,
                }
            )
    return rows


def _one(table, **fields):
    rows = [row for row in table if all(row[field] == value for field, value in fields.items())]
    assert len(rows) == 1, fields
    return rows[0]


def test_pairwise_timing_margins_and_seed_breakdown():
    rows = _runs("a", "roc_auc", {"full": ((0.798, 0.808, 0.798), (1.1, 1)), "original": (0.8, 1)})
    rows += _runs(
        "b", "log_loss", {"full": (0.506, 1.04), "original": (0.5, 0.96), "stack": (0.5, 1)}, panel="confirm"
    )
    rows += _runs("c", "rmse", {"full": (0.99, 5), "original": (1, 5)})
    rows += _runs("d", "rmse", {"original": (1, 1), "full": (0.1, 1)})[:-1]
    summary = stats.summarize(rows)

    control = {"regime": "time", "arm": "full", "comparator": "original"}
    all_time = _one(summary.comparisons, **control, scope="all", cohort="all_time")
    matched = _one(summary.comparisons, **control, scope="all", cohort="matched_time")
    auc = _one(summary.comparisons, **control, scope="roc_auc", cohort="matched_time")
    confirm = _one(summary.comparisons, **control, scope="confirm", cohort="all_time")
    assert (all_time["eligible_tasks"], all_time["observed_tasks"], all_time["complete_tasks"]) == (105, 4, 3)
    assert (all_time["wins"], all_time["ties"], all_time["losses"]) == (1, 1, 1)
    assert all_time["net_win_rate_ci95_low"] == all_time["net_win_rate_ci95_high"] == 0
    assert all_time["arm_mean"] is None
    assert (matched["wins"], matched["ties"], matched["losses"]) == (1, 1, 0)
    assert matched["coverage"] == pytest.approx(2 / 105)
    assert matched["matched_coverage_among_complete"] == pytest.approx(2 / 3)
    assert matched["seed_reversal_tasks"] == 1
    assert matched["seed_137_wins"] == 1
    assert not matched["complete_panel"]
    assert matched["pooled_time_within_2pct"]
    assert not matched["overall_time_matched"]
    assert not auc["pooled_time_within_2pct"]
    assert auc["comparator_mean"] == pytest.approx(0.8)
    assert auc["mean_improvement"] == pytest.approx((0.798 + 0.808 + 0.798) / 3 - 0.8)
    rmse = _one(summary.comparisons, **control, scope="rmse", cohort="matched_time")
    assert rmse["arm_mean"] is None
    assert confirm["eligible_tasks"] == 36
    assert confirm["matched_tasks"] == 0

    a = _one(summary.datasets, **control, key="a")
    b = _one(summary.datasets, **control, key="b")
    c = _one(summary.datasets, **control, key="c")
    d = _one(summary.datasets, **control, key="d")
    assert a["matched_time"]
    assert a["cases_within_5pct"] == 3
    assert a["max_case_time_spread"] == pytest.approx(0.1)
    assert not b["matched_time"]
    assert _one(summary.datasets, regime="time", arm="full", comparator="stack", key="b")["matched_time"]
    assert b["practical_sign"] == -1
    assert c["margin_units"] == 1
    assert c["practical_sign"] == 0
    assert (d["complete"], d["arm_cases"], d["comparator_cases"]) == (False, 5, 6)
    assert "arm_score" not in d

    seed = _one(summary.seeds, **control, key="a", seed=42)
    assert seed["practical_sign"] == -1
    assert seed["dataset_matched_time"]
    resource = _one(summary.resources, regime="time", arm="full", scope="confirm")
    assert resource["expected_fits"] == 36 * 6
    assert (resource["fits"], resource["trials_sum"], resource["members_mean"]) == (6, 90, 3)
    assert resource["seconds_sum"] == pytest.approx(6.24)
    assert resource["repeat_sum"] == pytest.approx(0.312)


def test_complete_panel_and_pooled_time_are_separate_requirements():
    controls = {"stack": (0.5, 1), "original": (0.5, 1.03), "single": (0.5, 1.06)}
    rows = []
    for panel, counts in stats.PANEL_COUNTS.items():
        for metric, count in counts.items():
            arms = {"full": (0.6 if metric == "roc_auc" else 0.4, 1), **controls}
            for number in range(count):
                rows.extend(_runs(f"{panel}-{metric}-{number}", metric, arms, panel=panel))
    summary = stats.summarize(rows)
    common = {"regime": "time", "arm": "full", "scope": "all", "cohort": "matched_time"}
    stack = _one(summary.comparisons, **common, comparator="stack")
    original = _one(summary.comparisons, **common, comparator="original")
    single = _one(summary.comparisons, **common, comparator="single")
    assert stack["complete_panel"] and stack["overall_time_matched"]
    assert stack["time_qualified_coverage"] == 1
    assert stack["directional_improvement"]
    assert original["complete_panel"] and original["time_qualified_coverage"] == 1
    assert original["pooled_time_spread"] == pytest.approx(0.03)
    assert not original["overall_time_matched"]
    assert not original["directional_improvement"]
    assert single["complete_panel"] and single["time_qualified_coverage"] == 0
    assert single["pooled_time_within_2pct"] is None
    assert not single["overall_time_matched"]


def test_holm_family_has_only_six_primary_rows_even_with_missing_tests():
    arms = {"full": (0.805, 1), "stack": (0.8, 1), "original": (0.8, 1), "single": (0.8, 1)}
    rows = [row for i in range(8) for row in _runs(f"task{i}", "roc_auc", arms, regime="trials")]
    summary = stats.summarize(rows)
    family = [row for row in summary.comparisons if row["primary"]]
    assert len(family) == 6
    assert {(r["regime"], r["arm"], r["comparator"]) for r in family} == {
        (regime, "full", control) for regime in stats.REGIMES for control in stats.CONTROLS
    }
    for row in family:
        assert row["scope"] == "all"
        assert row["holm_family_size"] == 6
        if row["regime"] == "time":
            assert row["wilcoxon_p"] is row["holm_p"] is None
        else:
            assert row["wilcoxon_p"] == pytest.approx(2 / 2**8)
            assert row["holm_p"] == pytest.approx(6 * 2 / 2**8)
    assert all(
        row["wilcoxon_p"] is row["holm_p"] is None for row in summary.comparisons if not row["primary"]
    )
    ablations = {(r["arm"], r["comparator"]) for r in summary.comparisons if r["causal_ablation"]}
    assert ablations == {
        ("fast", "original"),
        ("guard", "fast"),
        ("continuous", "fast"),
        ("repeated", "fast"),
        ("metric", "continuous"),
        ("regularized", "metric"),
        ("repeat_reg", "regularized"),
        ("repeat_reg", "repeated"),
        ("stable", "repeat_reg"),
        ("full", "stable"),
        ("full", "fast"),
        ("blend", "fast"),
        ("blend", "stack"),
    }


def test_cli_rebuilds_all_reports_in_stable_order(tmp_path):
    rows = _runs("b", "rmse", {"full": (0.1, 1), "stack": (0, 1)})
    rows += _runs("a", "roc_auc", {"full": (0.81, 1), "stack": (0.8, 1)})
    runs = tmp_path / "runs.csv"
    out = tmp_path / "cli"
    with runs.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=stats.RUN_FIELDS)
        writer.writeheader()
        writer.writerows(reversed(rows))
    subprocess.run(
        [sys.executable, "-m", "benchmarks.study105.stats", "--runs", str(runs), "--out", str(out)],
        check=True,
    )
    direct = tmp_path / "direct"
    stats.write_reports(rows, direct)
    for name in ("datasets.csv", "comparisons.csv", "resources.csv", "seeds.csv"):
        assert (out / name).read_bytes() == (direct / name).read_bytes()
    with (out / "datasets.csv").open(encoding="utf-8", newline="") as handle:
        b = _one(csv.DictReader(handle), regime="time", arm="full", comparator="stack", key="b")
    assert b["relative_loss_improvement"] == ""
    assert b["practical_sign"] == "-1"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"score": float("nan")}, "nonnegative finite score"),
        ({"score": 1.01}, "AUC score"),
        ({"fold": 1}, "fold or seed"),
        ({"trials": 0}, "positive integer trials"),
        ({"regime": "trials", "trials": 14}, "15 completed trials"),
        ({"seconds": 2}, "equal to the timing components"),
        ({"repeat": -0.1}, "nonnegative finite repeat"),
        ({"panel": "confirm"}, "metadata varies"),
    ],
)
def test_invalid_runs_raise(change, message):
    rows = _runs("a", "roc_auc", {"full": (0.805, 1)})
    rows[-1].update(change)
    with pytest.raises(ValueError, match=message):
        stats.summarize(rows)


def test_duplicate_runs_raise():
    rows = _runs("a", "roc_auc", {"full": (0.805, 1)})
    with pytest.raises(ValueError, match="Duplicate selected run"):
        stats.summarize([*rows, rows[0]])
