"""Audit the design, nested aggregation and sensitivity checks offline."""

from xml.etree import ElementTree

import pytest

from benchmarks import timed_report as report
from benchmarks.run import _digest


def _record(method, fold, seed):
    row = {
        "fold": fold,
        "seed": seed,
        "train_rows": 90,
        "test_rows": 10,
        "seconds": 1.0,
        "target_seconds": 1.0,
        "search_seconds": 0.6,
        "post_seconds": 0.4,
        "trials": 24,
        "predict_seconds": 0.002,
        "score": 0.5,
    }
    if method == "stack":
        row["stack"] = {"learners": ["rf", "lgbm"]}
        row["score"] = 0.55
    if method == "vote":
        score = 0.8 if seed == 137 else 0.4
        row.update(
            candidates=24,
            positions=3,
            trajectory=[1, 2, 1] + [4] * 12,
            weights={"1": 2 / 3, "2": 1 / 3},
            selection_seconds=0.1,
            refit_seconds=0.2,
            validation_vote=0.7,
            validation_single=0.6,
            score=score,
            strategy="vote",
            auto_score=score,
            shared_single_score=0.9,
        )
    return row


@pytest.fixture
def artifact(monkeypatch):
    monkeypatch.setattr(report, "TASKS", {12: ("task", "roc_auc")})
    monkeypatch.setattr(report, "BUDGETS", {12: {"seconds_per_fit": 1.0}})
    config = {"seeds": list(report.SEEDS), "source_sha256": {}}
    blocks = [
        {
            "task_id": 12,
            "method": m,
            "name": "task",
            "metric": "roc_auc",
            "fingerprint": "abc",
            "rows": [_record(m, f, s) for f, s in report.CASES],
        }
        for m in report.METHODS
    ]
    return {"configuration": config, "configuration_id": _digest(config), "blocks": blocks}


def test_inference_averages_seeds_before_counting_fold_wins(artifact):
    rows = report.paired_rows(artifact)
    summary = report.summarize(rows)
    key = "vote_vs_single"
    assert summary["individual_counts"][key] == {"wins": 10, "ties": 0, "losses": 20}
    assert summary["fold_counts"][key] == {"wins": 10, "ties": 0, "losses": 0}
    assert summary["task_counts"][key] == {"wins": 1, "ties": 0, "losses": 0}
    assert summary["median_counts"][key] == {"wins": 0, "ties": 0, "losses": 1}
    assert summary["first_place"]["stack"] == 1
    assert summary["tasks"][0]["seed_sd"]["vote"] == pytest.approx(0.2309401077)
    assert summary["mean_ranks"] == {"single": 3, "vote": 2, "stack": 1}
    assert summary["fit_plus_predict"]["vote"] == pytest.approx(30.06)
    assert summary["within_5pct"]["tasks"] == 1
    root = ElementTree.fromstring(report.chart(summary))
    assert root.tag.endswith("svg")
    assert "Seed 137" in report.tables(summary)
    assert "0.533333" in report.tables(summary)


def test_timing_misses_remain_in_primary_and_metrics_reverse_direction(artifact):
    rows = report.paired_rows(artifact)
    for row in rows:
        row["stack_seconds"] = 1.06
        row["metric"] = "rmse"
    summary = report.summarize(rows)
    assert summary["spread"] == pytest.approx(0.06)
    assert not summary["within_2pct_overall"]
    assert summary["within_5pct"]["tasks"] == 0
    assert summary["task_counts"]["vote_vs_single"]["losses"] == 1
    assert summary["mean_ranks"] == {"single": 1, "vote": 2, "stack": 3}


@pytest.mark.parametrize(
    ("key", "incorrect", "message"),
    [
        ("seed", 22, "design"),
        ("seconds", 0.99, "elapsed"),
        ("target_seconds", 1.001, "allowance"),
        ("trials", 15, "Trial count"),
        ("weights", {"1": 1}, "Weights"),
        ("strategy", "single", "validation"),
        ("auto_score", 0.9, "validation"),
        ("positions", 0, "trajectory"),
        ("score", float("inf"), "prediction"),
    ],
)
def test_bad_row_cannot_pass_audit(artifact, key, incorrect, message):
    artifact["blocks"][-1]["rows"][0][key] = incorrect
    with pytest.raises(ValueError, match=message):
        report.paired_rows(artifact)


def test_missing_or_unpaired_fits_cannot_pass(artifact):
    artifact["blocks"][-1]["fingerprint"] = "different"
    with pytest.raises(ValueError, match="fingerprint"):
        report.paired_rows(artifact)
    artifact["blocks"].pop()
    with pytest.raises(ValueError, match="complete"):
        report.paired_rows(artifact)
