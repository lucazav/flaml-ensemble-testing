import json
from copy import deepcopy

import pytest

from benchmarks import expanded_portfolio_report as report
from benchmarks import expanded_portfolio_run as runner
from benchmarks import portfolio_run, timed
from benchmarks.run import _digest
from flaml_portfolio.portfolio import Point


@pytest.fixture(scope="module")
def smoke_inputs():
    config = runner.configuration(1, smoke=True)
    artifacts = runner._artifacts()
    partitions = report.previous._smoke_partitions()
    return config, artifacts, partitions


def _block(config, artifacts, partitions, task, method):
    panel, level = "synthetic", "smoke"
    name, metric = portfolio_run.SMOKE_TASKS[task]
    nominal = config["budgets"][panel][level][str(task)]["seconds_per_fit"]
    artifact = artifacts[method]
    points = artifact.by_kind[report.previous.KIND[metric]][: report.PREFIX[method]] if artifact else ()
    events = [
        {
            "learner": point.learner,
            "trial_id": i,
            "queue_position": i // 3,
            "valid": True,
            "seconds": 0.001,
            **{field: point.config for field in ("requested", "dispatched", "effective")},
            **{f"{field}_id": point.id for field in ("requested", "dispatched", "effective")},
        }
        for i, point in enumerate(points)
    ]
    winner = points[0] if points else artifacts["three"].by_kind[report.previous.KIND[metric]][0]
    starts = {
        **dict.fromkeys(("planned", "accepted", "dispatched"), len(events)),
        "skipped": 0,
        "skipped_ids": [],
        "events": events,
    }
    header = {
        "panel": panel,
        "level": level,
        "task_id": task,
        "method": method,
        "name": name,
        "metric": metric,
        "nominal_seconds": nominal,
        "configuration_id": _digest(config),
        "train_only": False,
        "data_fingerprint": partitions[task, config["cases"][0][0]][0],
        **{field: config[field] for field in ("code_digest", "environment_digest", "portfolio_digest")},
        **config["trial_limits"][panel],
    }
    rows = []
    for fold, seed in config["cases"]:
        target = timed.allowance(nominal, rows)
        row = {field: header[field] for field in portfolio_run.IDENTITY_FIELDS if field in header} | {
            "fold": fold,
            "seed": seed,
            **dict(zip(report.previous.PARTITION_FIELDS, partitions[task, fold])),
            "status": "ok",
            "error": None,
            "strategy": "vote",
            "learner": winner.learner,
            "config_id": winner.id,
            "trials": 6,
            "portfolio_trials": len(events),
            "cfo_trials": 6 - len(events),
            "starts": deepcopy(starts),
            "candidates": 6,
            "positions": 1,
            "trajectory": [0] * header["max_trials"],
            "members": [
                {
                    "learner": winner.learner,
                    "trial_id": 0,
                    "config_id": winner.id,
                    "count": 1,
                    "weight": 1.0,
                    "score": 0.5,
                }
            ],
            "validation_vote": 0.5,
            "validation_single": 0.5,
            "score": 0.6,
            "auto_score": 0.5,
            "shared_single_score": 0.5,
            "predict_seconds": 0.01,
            "warm_predict_seconds": 0.01,
            "shared_single_predict_seconds": 0.01,
            "target_seconds": target,
            "seconds": 0.27,
            "search_seconds": 0.2,
            "post_seconds": 0.07,
            "selection_seconds": 0.02,
            "native_refit_seconds": 0.02,
            "extra_refit_seconds": 0.02,
            "overrun_seconds": max(0.0, 0.27 - target),
            "cost_proxy": 0.1,
            "model_bytes": 100,
            "peak_memory_bytes": 1000,
        }
        row["key"] = portfolio_run.case_key(row)
        row["record_sha256"] = portfolio_run.record_digest(row)
        rows.append(row)
    return header | {"rows": rows}


def test_six_start_block_audits_both_cycles_partition_and_timing_history(smoke_inputs):
    config, artifacts, partitions = smoke_inputs
    config = config | {"cases": [[config["cases"][0][0], 42], [config["cases"][0][0], 137]]}
    block = _block(config, artifacts, partitions, -1, "six")
    args = config, block["configuration_id"], artifacts, partitions
    report._audit_block(block, *args, set())
    row = block["rows"][1]
    assert row["target_seconds"] < block["nominal_seconds"]
    event = row["starts"]["events"][3]
    assert event["learner"] == row["starts"]["events"][0]["learner"]
    event["queue_position"] = 0
    row["record_sha256"] = portfolio_run.record_digest(row)
    with pytest.raises(ValueError, match="start 3 differs"):
        report._audit_block(block, *args, set())
    event["queue_position"] = 1
    event["dispatched"]["n_estimators"] += 1
    event["dispatched_id"] = Point.from_dict(event["learner"], event["dispatched"]).id
    row["record_sha256"] = portfolio_run.record_digest(row)
    with pytest.raises(ValueError, match="start configurations differ"):
        report._audit_block(block, *args, set())
    event["dispatched"] = event["requested"].copy()
    event["dispatched_id"] = event["requested_id"]
    row["split_fingerprint"] = _digest("different fold")
    row["record_sha256"] = portfolio_run.record_digest(row)
    with pytest.raises(ValueError, match="differs from the reference"):
        report._audit_block(block, *args, set())
    row["split_fingerprint"] = block["rows"][0]["split_fingerprint"]
    row["target_seconds"] = block["nominal_seconds"]
    row["record_sha256"] = portfolio_run.record_digest(row)
    with pytest.raises(ValueError, match="timing history"):
        report._audit_block(block, *args, set())


def test_report_cli_writes_audited_smoke_outputs(smoke_inputs, tmp_path):
    config, artifacts, partitions = smoke_inputs
    raw = {
        "configuration": config,
        "configuration_id": _digest(config),
        "blocks": [
            _block(config, artifacts, partitions, task, method) for task, method, _ in runner.jobs(config)
        ],
    }
    path = tmp_path / "runs.json.gz"
    runner.write_archive(path, raw)
    output = tmp_path / "report"
    assert report.main(["--input", str(path), "--output", str(output)]) == 0
    summary = json.loads((output / "summary.json").read_text())
    assert summary["sha256"] == _digest({key: value for key, value in summary.items() if key != "sha256"})
    assert summary["fit_records"] == 9
    assert summary["paired_cases"] == 3
    assert summary["primary"]["comparison"] == "six_vs_three"
    cell = summary["panels"]["synthetic"]["smoke"]
    assert set(cell["comparisons"]) == {"six_vs_three", "six_vs_cfo", "three_vs_cfo"}
    assert cell["comparisons"]["six_vs_three"]["timing"]["full"]["matched"]
    six = cell["resources"]["by_method"]["six"]
    assert six["fits_at_minimum"] == 3
    assert six["portfolio_seconds"] == pytest.approx(0.018)
    assert six["second_cycle_seconds"] == pytest.approx(0.009)
    assert "Six starts vs Three starts" in (output / "REPORT.md").read_text()
    assert "Second-cycle trial s" in (output / "TASKS.md").read_text()
    assert "six_second_cycle_seconds" in (output / "paired.csv").read_text().splitlines()[0]
    raw["blocks"].pop()
    with pytest.raises(ValueError, match="missing or unexpected independent blocks"):
        report.audit_run(raw)


def test_distinct_same_family_members_and_second_cycle_counts(smoke_inputs):
    config, artifacts, partitions = smoke_inputs
    blocks = [_block(config, artifacts, partitions, task, method) for task, method, _ in runner.jobs(config)]
    selected = next(block for block in blocks if block["method"] == "six")
    row = selected["rows"][0]
    member = row["members"][0]
    row["members"].append(dict(member, trial_id=3))
    pairs, _ = report._paired_rows({"blocks": blocks})
    pair = next(pair for pair in pairs if pair["task_id"] == selected["task_id"])
    assert pair["six_vote_uses_second_cycle"]
    assert not pair["six_vote_same_family_distinct"]
    row["members"][-1]["config_id"] = row["starts"]["events"][3]["effective_id"]
    pairs, _ = report._paired_rows({"blocks": blocks})
    pair = next(pair for pair in pairs if pair["task_id"] == selected["task_id"])
    assert pair["six_vote_same_family_distinct"]
    assert pair["six_vote_both_starts"]


def test_pairwise_time_subset_retains_failure_sensitivity(smoke_inputs):
    config, artifacts, partitions = smoke_inputs
    blocks = [_block(config, artifacts, partitions, task, method) for task, method, _ in runner.jobs(config)]
    pairs, _ = report._paired_rows({"blocks": blocks})
    pairs[0]["six_seconds"] = 2 * pairs[0]["three_seconds"]
    pairs[1]["six"] = None
    result = report.summarize_pairs(pairs, draws=20)["panels"]["synthetic"]["smoke"]["comparisons"]
    six = result["six_vs_three"]
    assert six["all_exact"]["tasks"] == 2
    assert six["timing"]["tasks_within_limit"] == [pairs[1]["task_id"], pairs[2]["task_id"]]
    assert six["timing"]["within_task_time_limit"]["within_pool_limit"]
    assert not six["timing"]["within_task_time_limit"]["matched"]
    assert six["within_task_time_limit"]["tasks"] == 1
    assert six["within_task_time_limit_failure_sensitivity"]["tasks"] == 2
    assert result["three_vs_cfo"]["timing"]["full"]["matched"]
