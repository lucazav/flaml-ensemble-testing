"""Exercise the schedule and a resumable two-cycle fit before measured training."""

import pytest

from benchmarks import expanded_portfolio_run as run
from benchmarks import portfolio_run as shared


def test_same_tasks_and_complete_schedule():
    cfg = run.configuration(4)
    schedule = run.jobs(cfg)
    assert len(schedule) == len(set(schedule)) == 141
    assert len({task for task, _, _ in schedule}) == 29
    assert cfg["cases"] == [list(case) for case in shared.timed.CASES]
    assert all(level == 2 for _, _, level in schedule[:27])
    assert {limit["min_trials"] for limit in cfg["trial_limits"].values()} == {6}
    assert cfg["settings"]["portfolio_prefixes"] == {"cfo": 0, "three": 3, "six": 6}


def test_resume_keeps_exact_arm_and_does_not_repeat_the_fit(tmp_path, monkeypatch):
    cfg = run.configuration(1, smoke=True)
    artifact = run._artifacts()["six"]
    task, method, level = next(job for job in run.jobs(cfg) if job[1] == "six")
    options = {
        "config": cfg,
        "portfolio": artifact,
        "cache": tmp_path / "cache",
        "checkpoints": tmp_path / "fits",
    }
    block = run.run_block(task, method, level, **options)
    row = block["rows"][0]
    assert row["status"] == "ok", row["error"]
    assert row["portfolio_trials"] == 6 and row["trials"] >= 6
    events = row["starts"]["events"]
    assert [event["queue_position"] for event in events] == [0, 0, 0, 1, 1, 1]
    assert len({e["requested_id"] for e in events}) == 6
    assert row["record_sha256"] == shared.record_digest(row)

    def unexpected_fit(*args, **kwargs):
        pytest.fail("A valid checkpoint should avoid refitting")

    monkeypatch.setattr(run, "_run_case", unexpected_fit)
    assert run.run_block(task, method, level, **options) == block
    with pytest.raises(ValueError, match="Incorrect portfolio"):
        run.run_block(task, "three", level, **options)
