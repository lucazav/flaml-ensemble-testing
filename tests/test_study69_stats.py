import csv
from itertools import product

import pytest

from benchmarks.study69.stats import SEEDS, write_reports


def _rows(key, metric, arms, *, regime="time"):
    rows = []
    for arm, (scores, seconds) in arms.items():
        for fold, seed in product((0, 5), SEEDS):
            value = scores[SEEDS.index(seed)] if isinstance(scores, tuple) else scores
            rows.append(
                {
                    "key": key,
                    "name": f"Dataset {key}",
                    "metric": metric,
                    "arm": arm,
                    "regime": regime,
                    "fold": fold,
                    "seed": seed,
                    "score": value,
                    "seconds": seconds,
                    "trials": 15,
                    "members": 3,
                    "warnings": 0,
                }
            )
    return rows


def _read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _only(rows, **fields):
    matches = [row for row in rows if all(row[field] == value for field, value in fields.items())]
    assert len(matches) == 1
    return matches[0]


def test_match_coverage_pooling_metric_scopes_and_seed_reversals(tmp_path):
    rows = _rows(
        "a", "roc_auc", {"ensemble": ((0.798, 0.808, 0.798), 1.05), "stack": (0.8, 1), "scaled": (0.8, 1)}
    )
    rows += _rows("b", "log_loss", {"ensemble": (0.4949, 2.101), "stack": (0.5, 2), "scaled": (0.5, 2)})
    rows += _rows("c", "rmse", {"ensemble": (0.99, 5), "stack": (1, 5)})
    write_reports(rows, tmp_path)

    comparisons = _read(tmp_path / "comparisons.csv")
    control = {"arm": "ensemble", "comparator": "stack"}
    all_time = _only(comparisons, **control, scope="all", cohort="all_time_exploratory")
    matched = _only(comparisons, **control, scope="all", cohort="matched_time_exploratory")
    classes = _only(comparisons, **control, scope="classification", cohort="matched_time_exploratory")
    scaled = _only(
        comparisons, arm="ensemble", comparator="scaled", scope="all", cohort="all_time_exploratory"
    )

    assert (all_time["eligible_tasks"], all_time["complete_tasks"], all_time["matched_tasks"]) == (
        "3",
        "3",
        "2",
    )
    assert (all_time["wins"], all_time["ties"], all_time["losses"]) == ("2", "1", "0")
    assert (matched["wins"], matched["ties"], matched["losses"]) == ("1", "1", "0")
    assert float(matched["coverage"]) == pytest.approx(2 / 3)
    assert matched["seed_reversal_tasks"] == "1"
    assert (matched["seed_42_wins"], matched["seed_137_wins"], matched["seed_2026_wins"]) == ("0", "1", "0")
    assert (matched["net_win_rate_ci95_low"], matched["net_win_rate_ci95_high"]) == ("0.5", "0.5")
    assert matched["pooled_time_within_2pct"] == "True"
    assert classes["pooled_time_within_2pct"] == "False"
    assert matched["aggregate_time_matched"] == "True"
    assert classes["aggregate_time_matched"] == "False"
    assert (scaled["eligible_tasks"], scaled["tasks"]) == ("2", "2")

    datasets = _read(tmp_path / "datasets.csv")
    a = _only(datasets, **control, key="a", regime="time")
    b = _only(datasets, **control, key="b", regime="time")
    c = _only(datasets, **control, key="c", regime="time")
    assert a["matched_time"] == "True"
    assert float(a["arm_score"]) == pytest.approx((0.798 + 0.808 + 0.798) / 3)
    assert b["matched_time"] == "False"
    assert float(c["margin_units"]) == 1
    assert c["practical_sign"] == "0"

    seed_rows = _read(tmp_path / "seeds.csv")
    seed = _only(seed_rows, **control, key="a", seed="42")
    assert seed["practical_sign"] == "-1"
    assert seed["dataset_matched_time"] == "True"


def test_incomplete_pairs_do_not_enter_even_exploratory_counts(tmp_path):
    rows = _rows("a", "log_loss", {"fast": (0.45, 1), "stack": (0.5, 1)}, regime="trials")
    rows += _rows("b", "log_loss", {"stack": (0.5, 1), "fast": (0.1, 1)}, regime="trials")[:-1]
    write_reports(rows, tmp_path)

    control = {"arm": "fast", "comparator": "stack"}
    report = _only(_read(tmp_path / "comparisons.csv"), **control, scope="all", cohort="fixed_trials")
    row = _only(_read(tmp_path / "datasets.csv"), **control, key="b")
    assert report["eligible_tasks"] == "2"
    assert (report["complete_tasks"], report["wins"]) == ("1", "1")
    assert float(report["coverage"]) == 0.5
    assert report["matched_tasks"] == report["wilcoxon_p"] == ""
    assert row["complete"] == "False"
    assert row["arm_cases"] == "5"
    assert row["comparator_cases"] == "6"
    assert row["arm_score"] == ""


def test_warning_counts_and_inference_are_deterministic_with_a_fixed_family(tmp_path):
    arms = {"ensemble": (0.805, 1), "stack": (0.8, 1), "scaled": (0.8, 1)}
    rows = [row for i in range(8) for row in _rows(f"task{i}", "roc_auc", arms)]
    for row in rows:
        if row["arm"] == "ensemble":
            row["warnings"] = 2
    write_reports(rows, tmp_path / "one")
    write_reports(list(reversed(rows)), tmp_path / "two")
    for name in ("datasets.csv", "comparisons.csv", "seeds.csv"):
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes()

    comparisons = _read(tmp_path / "one" / "comparisons.csv")
    fields = {"arm": "ensemble", "comparator": "stack", "cohort": "matched_time_exploratory"}
    all_tasks = _only(comparisons, **fields, scope="all")
    auc = _only(comparisons, **fields, scope="roc_auc")
    no_matches = _only(comparisons, arm="fast", comparator="stack", scope="all", cohort=fields["cohort"])
    assert all_tasks["arm_warnings_sum"] == "96"
    assert all_tasks["holm_family_size"] == "16"
    assert float(all_tasks["wilcoxon_p"]) == pytest.approx(2 / 2**8)
    assert float(all_tasks["holm_p"]) == pytest.approx(16 * 2 / 2**8)
    assert auc["wilcoxon_p"] == auc["holm_p"] == ""
    assert no_matches["wilcoxon_p"] == no_matches["holm_p"] == ""
    assert no_matches["holm_family_size"] == "16"


def test_zero_baseline_loss_has_a_defined_practical_outcome(tmp_path):
    rows = _rows("a", "rmse", {"cost": (0.1, 1), "stack": (0, 1)})
    write_reports(rows, tmp_path)
    dataset = _only(_read(tmp_path / "datasets.csv"), key="a", arm="cost", comparator="stack")
    comparison = _only(
        _read(tmp_path / "comparisons.csv"),
        arm="cost",
        comparator="stack",
        scope="all",
        cohort="matched_time_exploratory",
    )
    assert dataset["relative_loss_improvement"] == ""
    assert dataset["margin_units"] == "-inf"
    assert (comparison["wins"], comparison["losses"]) == ("0", "1")
    assert float(comparison["wilcoxon_p"]) == 1


def test_corrective_and_scaled_only_overlap_on_log_loss(tmp_path):
    rows = _rows("a", "roc_auc", {"scaled": (0.7, 1)})
    rows += _rows("b", "log_loss", {"corrective": (0.4, 1), "scaled": (0.5, 1)})
    rows += _rows("c", "rmse", {"corrective": (0.8, 1)})
    write_reports(rows, tmp_path)
    datasets = [
        row
        for row in _read(tmp_path / "datasets.csv")
        if (row["arm"], row["comparator"]) == ("corrective", "scaled")
    ]
    assert [row["key"] for row in datasets] == ["b"]


def test_selected_runs_reject_duplicates_instead_of_silently_overwriting(tmp_path):
    rows = _rows("b", "log_loss", {"stack": (0.5, 1)})
    with pytest.raises(ValueError, match="Duplicate selected run"):
        write_reports([*rows, rows[0]], tmp_path)
