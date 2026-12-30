"""Exercise the schedule and checkpoint contract before launching measured fits."""

import pytest

from benchmarks import cost_portfolio_run as run
from benchmarks import portfolio_run as shared


def test_main_schedule_and_time_accounts():
    config = run.configuration(4)
    schedule = run.jobs(config)
    assert len(schedule) == len(set(schedule)) == 141
    assert len({task for task, _, _ in schedule}) == 29
    assert len(config["cases"]) == 30
    assert all(level == 2 for _, _, level in schedule[:27])
    assert {limit["min_trials"] for limit in config["trial_limits"].values()} == {3}
    assert config["portfolio_digests"]["cfo"] is None
    assert config["portfolio_digests"]["v1"] != config["portfolio_digests"]["cost"]


def test_smoke_resume_rejects_conflicting_portfolio(tmp_path):
    config = run.configuration(1, smoke=True)
    artifact = run._artifacts()["cost"]
    task, method, level = next(job for job in run.jobs(config) if job[1] == "cost")
    opts = {
        "config": config,
        "portfolio": artifact,
        "cache": tmp_path / "cache",
        "checkpoints": tmp_path / "cases",
    }
    block = run.run_block(task, method, level, **opts)
    row = block["rows"][0]
    assert row["status"] == "ok"
    assert row["trials"] >= 3
    assert row["starts"]["planned"] == row["starts"]["dispatched"] == 3
    assert run.run_block(task, method, level, **opts) == block
    changed = dict(config, portfolio_digest="a" * 64)
    with pytest.raises(ValueError, match="identity"):
        run.run_block(task, method, level, **(opts | {"config": changed}))
    assert row["record_sha256"] == shared.record_digest(row)
