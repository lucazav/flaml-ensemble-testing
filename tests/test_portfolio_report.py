import pytest

from benchmarks.portfolio_report import (
    _audit_member_weights,
    _audit_selection,
    _audit_timing,
    summarize_pairs,
)


def _pair(task, metric, fold=0, seed=42, **scores):
    return {
        "panel": "later",
        "level": 2,
        "task_id": task,
        "name": f"task {task}",
        "metric": metric,
        "fold": fold,
        "seed": seed,
        **dict.fromkeys(("single", "stack", "vote", "hybrid"), 0.6),
        **{f"{m}_status": "ok" for m in ("single", "stack", "vote", "hybrid")},
        **{f"{m}_seconds": 1.0 for m in ("single", "stack", "vote", "hybrid")},
        **{f"{m}_warm_predict_seconds": 0.01 for m in ("single", "stack", "vote", "hybrid")},
        **scores,
    }


def test_stress_case_links_resolve_for_a_custom_report(tmp_path):
    from benchmarks.portfolio_report import ROOT, render

    summary = {
        "fit_records": 0,
        "failures": [],
        "panels": {},
        "draws": 10000,
        "hybrid_votes_without_native": 0,
        "raw_file": "runs.json",
        "sha256": "0" * 64,
        "inspections": {
            "car": {
                "published_cases": [],
                "largest_log_loss": dict.fromkeys(("hybrid", "vote", "stack", "single"), 1.0),
            },
            "phishing_websites": {
                "comparison": None,
                "previously_audited_matching_rows": 1,
                "previously_audited_total_rows": 2,
                "practical_counts_excluding_task": {"wins": 0, "ties": 0, "losses": 0},
            },
        },
    }
    report = render(summary, output=tmp_path)
    for label, filename in (
        ("Published replay", "multiseed/REPORT.md"),
        ("Input audit", "validation/data_checks.csv"),
    ):
        target = report.split(f"[{label}](", 1)[1].split(")", 1)[0]
        assert (tmp_path / target).resolve() == ROOT / "results" / filename


def test_time_breakdown_tracks_minimum_and_overruns_separately():
    from benchmarks.portfolio_report import _task_diagnostics

    rows = [
        _pair(
            1,
            "roc_auc",
            seed=seed,
            nominal_seconds=3.0,
            min_trials=9,
            hybrid_trials=trials,
            hybrid_search_seconds=search,
            hybrid_post_seconds=final,
            hybrid_seconds=search + final,
            vote_trials=30,
            vote_seconds=3.0,
            hybrid=score,
            vote=0.6,
        )
        for seed, trials, search, final, score in ((42, 9, 4.0, 1.0, 0.8), (137, 13, 1.0, 0.5, 0.4))
    ]
    entry = _task_diagnostics(rows)
    assert entry["hybrid_at_minimum"] == 1
    assert entry["hybrid_search_over_nominal"] == 1
    assert entry["hybrid_trials"] == 11
    assert entry["vote_trials"] == 30
    assert entry["hybrid_mean_search"] == 2.5
    assert entry["hybrid_mean_post"] == 0.75
    assert entry["scores"]["hybrid"] == pytest.approx(0.6)
    rows[0].update(hybrid_status="failed", hybrid=None)
    assert _task_diagnostics(rows)["scores"]["hybrid"] is None


def test_reporting_contract():
    rows = [
        _pair(1, "roc_auc", vote=0.595, hybrid=0.599),
        _pair(2, "log_loss", vote=0.5, hybrid=0.493),
        _pair(3, "rmse", vote=0.0, hybrid=1.0),
        _pair(4, "rmse", vote=0.7, hybrid=0.7 + 1e-12),
        _pair(5, "log_loss", vote=0.5, hybrid=0.5),
        _pair(6, "roc_auc", vote=0.55, hybrid=None, hybrid_status="failed", hybrid_openml_fallback_score=0.5),
        _pair(7, "rmse", hybrid_fallback_reason="refit error"),
    ]
    result = summarize_pairs(rows, draws=100)["panels"]["later"]["2"]
    comparison = result["comparisons"]["hybrid_vs_vote"]
    assert comparison["raw"] == {"wins": 2, "ties": 3, "losses": 1}
    assert comparison["practical"] == {"wins": 2, "ties": 3, "losses": 1}
    assert comparison["conservative"] == {"wins": 0, "ties": 5, "losses": 1}
    assert comparison["cases"] == {"expected": 7, "observed": 6}
    assert comparison["tasks"] == 6
    assert comparison["by_metric"]["rmse"]["bootstrap_95"] == pytest.approx([-1.0, 0.0])
    assert result["failure_sensitivity"]["hybrid_vs_vote"]["practical"]["losses"] == 2
    assert result["fit_status"]["hybrid"] == {"ok": 6, "failed": 1, "fallbacks": 1}
    comparisons = [row["comparison"] for row in comparison["task_results"]]
    assert comparisons[0]["auc_difference"] == pytest.approx(0.004)
    assert comparisons[1]["relative_loss_reduction"] == pytest.approx(0.014)
    assert comparisons[2]["absolute_loss_reduction"] == -1
    assert comparisons[2]["relative_loss_reduction"] is None
    assert result["mean_ranks"]["observed"]["hybrid"] != result["mean_ranks"]["sensitivity"]["hybrid"]
    replicated = [dict(row, seed=seed) for row in rows for seed in range(10)]
    replica = summarize_pairs(replicated, draws=100)["panels"]["later"]["2"]["comparisons"]["hybrid_vs_vote"]
    assert replica["tasks"] == comparison["tasks"]
    assert replica["practical"] == comparison["practical"]
    assert replica["by_metric"] == comparison["by_metric"]


def test_seed_averaging_gives_equal_weight_to_folds_then_tasks():
    summary = summarize_pairs(
        [
            _pair(1, "roc_auc", fold=0, seed=42, vote=0.5, hybrid=0.8),
            _pair(1, "roc_auc", fold=0, seed=137, vote=0.5, hybrid=0.6),
            _pair(1, "roc_auc", fold=1, seed=42, vote=0.5, hybrid=0.4),
            _pair(2, "roc_auc", fold=0, seed=42, vote=0.5, hybrid=0.4),
        ],
        draws=100,
    )["panels"]["later"]["2"]["comparisons"]["hybrid_vs_vote"]
    assert summary["task_results"][0]["comparison"]["auc_difference"] == pytest.approx(0.05)
    assert summary["by_metric"]["roc_auc"]["median_change"] == pytest.approx(-0.025)
    assert summary["raw"] == {"wins": 1, "ties": 0, "losses": 1}


def test_timing_and_weight_audits():
    timing = {
        "task_id": 1,
        "method": "hybrid",
        "level": 2,
        "fold": 0,
        "seed": 42,
        "target_seconds": 2.0,
        "seconds": 2.5,
        "overrun_seconds": 0.5,
        "search_seconds": 1.0,
        "post_seconds": 1.5,
        "selection_seconds": 0.2,
        "native_refit_seconds": 0.4,
        "extra_refit_seconds": 0.6,
    }
    _audit_timing(timing, 2.0)
    with pytest.raises(ValueError, match="time"):
        _audit_timing(dict(timing, post_seconds=1.6), 2.0)
    with pytest.raises(ValueError, match="allowance"):
        _audit_timing(timing, 3.0)

    members = [
        {"trial_id": 0, "config_id": "rf-1", "learner": "rf", "count": 2, "weight": 2 / 3},
        {"trial_id": 1, "config_id": "lgbm-1", "learner": "lgbm", "count": 1, "weight": 1 / 3},
    ]
    _audit_member_weights(members, [0, 1, 0], 3, maximum=3)
    with pytest.raises(ValueError, match="weight"):
        _audit_member_weights([dict(members[0], weight=0.8), members[1]], [0, 1, 0], 3, maximum=3)
    with pytest.raises(ValueError, match="distinct"):
        _audit_member_weights([members[0], dict(members[1], config_id="rf-1")], [0, 1, 0], 3, maximum=3)


def test_audit_distinguishes_native_fallback_from_greedy_first_pick():
    settings = {"positions": 15, "max_candidates": 50, "max_members": 3}
    native_id, vote_id = "a" * 64, "b" * 64
    row = {
        "method": "hybrid",
        "learner": "rf",
        "config_id": native_id,
        "trials": 3,
        "candidates": 3,
        "positions": 1,
        "trajectory": [1] * 15,
        "validation_single": 0.5,
        "validation_vote": 1.0,
        "strategy": "vote",
        "fallback_reason": None,
        "members": [
            {"trial_id": 1, "learner": "lgbm", "config_id": vote_id, "count": 1, "weight": 1.0, "score": 1.0}
        ],
    }
    _audit_selection(row, "roc_auc", settings, max_trials=9)
    fallback = row | {
        "strategy": "single",
        "fallback_reason": "refit_failed:MemoryError",
        "members": [
            {"trial_id": 0, "learner": "rf", "config_id": native_id, "count": 1, "weight": 1.0, "score": 0.5}
        ],
    }
    _audit_selection(fallback, "roc_auc", settings, max_trials=9)
    with pytest.raises(ValueError, match="native search winner"):
        _audit_selection(fallback | {"members": row["members"]}, "roc_auc", settings, max_trials=9)
