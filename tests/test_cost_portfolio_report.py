from copy import deepcopy
from math import inf, nextafter

import pytest

from benchmarks import cost_portfolio_report as report
from benchmarks import portfolio_run, timed
from benchmarks.run import _digest
from flaml_portfolio import load_portfolio


def _pair(task, *, metric="roc_auc", fold=0, seed=42, **values):
    return {
        "panel": "later",
        "level": 2,
        "task_id": task,
        "name": f"task {task}",
        "metric": metric,
        "fold": fold,
        "seed": seed,
        "nominal_seconds": 10.0,
        **dict.fromkeys(report.METHODS, 0.6),
        **{f"{m}_seconds": 10.0 for m in report.METHODS},
        **{f"{m}_warm_predict_seconds": 2.0 for m in report.METHODS},
        **values,
    }


def _comparison(rows, name="cost_vs_v1"):
    return report.summarize_pairs(rows, draws=50)["panels"]["later"]["2"]["comparisons"][name]


def test_exact_task_weights_and_fallback_sensitivity():
    rows = [
        _pair(1, cost=0.8),
        _pair(1, seed=137, cost=0.6),
        _pair(1, fold=1, cost=0.4),
        _pair(2, metric="log_loss", cost=None, cost_openml_fallback_score=0.65, cost_error_phase="fit"),
        _pair(3, metric="rmse", v1=0, cost=0.1),
    ]
    comparison = _comparison(rows)
    observed = comparison["all_exact"]
    assert observed["tasks"] == 2
    assert observed["incomplete_tasks"] == [2]
    assert observed["cases"] == {"expected": 5, "observed": 4}
    assert observed["task_results"][0]["candidate"] == pytest.approx(0.55)
    assert observed["task_results"][1]["comparison"]["relative_loss_reduction"] is None
    assert observed["task_results"][1]["comparison"]["absolute_loss_reduction"] == pytest.approx(-0.1)
    assert observed["bootstrap_95"] == [-1, -1]
    assert observed["by_seed"]["137"]["tasks"] == 1
    assert comparison["timing"]["full"]["attempts_without_two_raw_scores"] == 1
    assert not comparison["timing"]["full"]["matched"]
    sensitivity = comparison["failure_sensitivity"]
    assert sensitivity["tasks"] == 3
    assert sensitivity["practical"] == {"wins": 0, "ties": 0, "losses": 3}
    assert comparison["resource_ratios"]["warm_predict_seconds"]["tasks"] == 2
    with pytest.raises(ValueError, match="Duplicate paired case"):
        _comparison(rows + rows[:1])


def test_timing_match_requires_symmetric_task_and_pooled_checks():
    rows = [
        _pair(1, cost_seconds=9.51, cost_warm_predict_seconds=1.0),
        _pair(2, cost_seconds=10.4),
        _pair(3, cost_seconds=20.0),
    ]
    comparison = _comparison(rows)
    timing = comparison["timing"]
    # A signed difference of -4.9% is a symmetric spread above 5%.
    assert timing["by_task"]["1"]["signed_ratio"] == pytest.approx(-0.049)
    assert timing["by_task"]["1"]["spread"] > 0.05
    assert timing["tasks_within_limit"] == [2]
    assert comparison["within_task_time_limit"]["tasks"] == 1
    assert not timing["within_task_time_limit"]["matched"]
    assert timing["within_task_time_limit"]["spread"] == pytest.approx(0.04)
    assert _comparison(rows, "v1_vs_cfo")["timing"]["full"]["matched"]

    rows[0]["cost_seconds"] = 9.6
    balanced = _comparison(rows)
    assert balanced["timing"]["tasks_within_limit"] == [1, 2]
    assert balanced["timing"]["within_task_time_limit"]["matched"]
    assert not balanced["timing"]["full"]["matched"]
    assert balanced["resource_ratios"]["warm_predict_seconds"]["by_task"]["1"]["median"] == 0.5


def _case(points):
    events = [
        {
            "learner": point.learner,
            "trial_id": trial,
            "queue_position": 0,
            "valid": True,
            **{field: point.id for field in ("requested_id", "dispatched_id", "effective_id")},
        }
        for trial, point in enumerate(points)
    ]
    return {
        "method": "v1",
        "learner": "rf",
        "config_id": points[0].id,
        "strategy": "vote",
        "status": "ok",
        "error": None,
        "trials": 3,
        "portfolio_trials": 3,
        "cfo_trials": 0,
        "starts": {
            "planned": 3,
            "accepted": 3,
            "dispatched": 3,
            "skipped": 0,
            "skipped_ids": [],
            "events": events,
        },
        "candidates": 3,
        "trajectory": [0] * 15,
        "positions": 1,
        "members": [
            {
                "learner": "rf",
                "trial_id": 0,
                "config_id": points[0].id,
                "count": 1,
                "weight": 1.0,
                "score": nextafter(1.0, inf),
            }
        ],
        "validation_vote": nextafter(1.0, inf),
        "validation_single": 1.0,
        "auto_score": 0.6,
        "shared_single_score": 0.6,
        "score": 0.7,
        "openml_fallback_score": 0.5,
        "target_seconds": 10.0,
        "seconds": 10.0,
        "overrun_seconds": 0.0,
        "search_seconds": 6.0,
        "post_seconds": 4.0,
        "selection_seconds": 1.0,
        "native_refit_seconds": 1.0,
        "extra_refit_seconds": 1.0,
        "cost_proxy": 0.1,
        "predict_seconds": 0.1,
        "warm_predict_seconds": 0.05,
        "model_bytes": 100,
        "peak_memory_bytes": 1000,
    }


def test_audit_checks_prefix_and_keeps_raw_vote_separate_from_gate():
    points = load_portfolio(portfolio_run.PORTFOLIO_FILE).by_kind["binary"][:3]
    row = _case(points)
    block = {"metric": "roc_auc", "min_trials": 3, "max_trials": 150}
    report._audit_case(row, block, 10.0, points)
    with pytest.raises(ValueError, match="validation gate"):
        report._audit_case(row | {"auto_score": row["score"]}, block, 10.0, points)
    corrupted = deepcopy(row)
    corrupted["starts"]["events"][1]["requested_id"] = points[0].id
    with pytest.raises(ValueError, match="artifact"):
        report._audit_case(corrupted, block, 10.0, points)
    with pytest.raises(ValueError, match="outer score"):
        report._audit_case(row | {"score": nextafter(1.0, inf)}, block, 10.0, points)


def test_block_audit_replays_prior_duration_and_checks_reference_partition():
    task = 168350
    _, metric = portfolio_run._tasks("later")[task]
    points = load_portfolio(portfolio_run.PORTFOLIO_FILE).by_kind[report.KIND[metric]][:3]
    limits = {"min_trials": 3, "max_trials": 150}
    cfg = {
        "budgets": {"later": {"2": {str(task): {"seconds_per_fit": 10.0}}}},
        "cases": [[0, 42], [0, 137]],
        "trial_limits": {"later": limits},
        **{field: _digest(field) for field in ("code_digest", "environment_digest", "portfolio_digest")},
    }
    config_id = _digest(cfg)
    header = {
        "panel": "later",
        "level": 2,
        "task_id": task,
        "method": "v1",
        "name": portfolio_run._tasks("later")[task][0],
        "metric": metric,
        "nominal_seconds": 10.0,
        "configuration_id": config_id,
        "train_only": False,
        "data_fingerprint": _digest("data"),
        **{field: cfg[field] for field in ("code_digest", "environment_digest", "portfolio_digest")},
        **limits,
    }
    base = _case(points) | {
        field: header[field] for field in portfolio_run.IDENTITY_FIELDS if field not in ("fold", "seed")
    }
    base.update(fold=0, train_rows=10, test_rows=2, split_fingerprint=_digest("partition"))
    first = base | {"seed": 42, "seconds": 13.0, "search_seconds": 9.0, "overrun_seconds": 3.0}
    assert timed.allowance(10.0, [first]) == 9.0
    second = base | {"seed": 137, "target_seconds": 9.0, "overrun_seconds": 1.0}
    for row in (first, second):
        row["key"] = portfolio_run.case_key(row)
        row["record_sha256"] = portfolio_run.record_digest(row)
    partitions = {(task, 0): tuple(base[field] for field in report.PARTITION_FIELDS)}
    artifacts = {"v1": load_portfolio(portfolio_run.PORTFOLIO_FILE)}
    block = header | {"rows": [first, second]}
    report._audit_block(block, cfg, config_id, artifacts, partitions, set())
    second["split_fingerprint"] = _digest("different partition")
    second["record_sha256"] = portfolio_run.record_digest(second)
    with pytest.raises(ValueError, match="reference"):
        report._audit_block(block, cfg, config_id, artifacts, partitions, set())
    second["split_fingerprint"] = base["split_fingerprint"]
    second["target_seconds"] = 10.0
    second["record_sha256"] = portfolio_run.record_digest(second)
    with pytest.raises(ValueError, match="timing history"):
        report._audit_block(block, cfg, config_id, artifacts, partitions, set())
