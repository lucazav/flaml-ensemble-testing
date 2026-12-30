"""Scheduling, cache isolation and integrity for the fixed-trial study."""

import gzip
import json
from unittest.mock import Mock

import pytest

from benchmarks import ablation_run as run
from benchmarks import portfolio_run, timed


def test_schedule():
    cfg = run.configuration(4)
    cases = run.expected_cases(cfg)
    assert len(cases) == 5220
    assert sum(c["trials"] for c in cases) == 117450
    assert {c["seed"] for c in cases} == set(timed.SEEDS)
    assert {c["fold"] for c in cases} == set(range(10))
    assert len({c["task_id"] for c in cases}) == 29
    assert len({run.case_key(c) for c in cases}) == len(cases)
    assert sorted({(c["trials"], c["prefix"]) for c in cases}) == [
        (15, 0),
        (15, 3),
        (15, 15),
        (30, 0),
        (30, 3),
        (30, 15),
    ]
    assert len(run.expected_cases(run.configuration(1, smoke=True))) == 18


def test_resume_and_failures(tmp_path):
    cfg = run.configuration(1, smoke=True)
    identity = run.expected_cases(cfg)[0]
    task = identity["task_id"]
    X, y, splits, fp = portfolio_run._load_task(task, tmp_path)
    train, test = splits[0]
    args = (identity, X, y, train, test, fp, None, tmp_path / "row.json")
    fit = Mock(return_value={"n_trials": 15})
    first = run.execute(*args, fit=fit)
    assert first["status"] == "ok"
    assert run.execute(*args, fit=fit) == first and fit.call_count == 1
    with pytest.raises(ValueError, match="identity"):
        run.execute(dict(identity, prefix=15), *args[1:], fit=fit)
    with pytest.raises(ValueError, match="identity"):
        run.execute(identity, X, y, train[::-1], test, fp, None, args[-1], fit=fit)
    with pytest.raises(ValueError, match="identity"):
        run.execute(dict(identity, configuration_id="a" * 64), *args[1:], fit=fit)
    args[-1].write_text(json.dumps(dict(first, n_trials=2)))
    with pytest.raises(ValueError, match="digest"):
        run.execute(*args, fit=fit)
    fit.side_effect = ValueError("synthetic")
    bad = run.execute(*args[:-1], tmp_path / "failed.json", fit=fit)
    assert bad["status"] == "failed" and bad["error"]["type"] == "ValueError"
    assert "n_trials" not in bad and "score" not in bad


def test_atomic_compression_and_isolated_output(tmp_path):
    path = tmp_path / "record.json.gz"
    run.write_archive(path, {"a": [1, 2.4]})
    saved = path.read_bytes()
    assert json.loads(gzip.decompress(saved)) == {"a": [1, 2.4]}
    run.write_archive(path, {"a": [1, 2.4]})
    assert path.read_bytes() == saved
    with pytest.raises(ValueError):
        run.write_archive(path, {"bad": float("nan")})
    assert path.read_bytes() == saved
    with pytest.raises(SystemExit):
        run.main(["--smoke", "--output", "results/ablation"])
