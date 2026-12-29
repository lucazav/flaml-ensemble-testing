import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from benchmarks import portfolio_run as runner
from benchmarks.timed import CASES


@pytest.fixture
def benchmark(monkeypatch, tmp_path):
    features = pd.DataFrame({"value": np.arange(20)})
    targets = np.arange(20, dtype=float)
    splits = {0: (np.arange(15), np.arange(15, 20))}
    inputs = []

    def load(task_id, cache):
        return features, targets, splits, "f" * 64

    def fit(X, y, metric, method, seed, budget, history, portfolio):
        nominal = budget["seconds_per_fit"]
        target = runner.timed.allowance(nominal, history)
        config_id = runner._digest([X["value"].tolist(), y.tolist(), seed])
        inputs.append({"config_id": config_id, "target": target, "history": list(history)})
        model = LinearRegression().fit(X, y)
        seconds = nominal * (3 if not history else 1)
        return model, {
            "target_seconds": target,
            "seconds": seconds,
            "cost_proxy": 0.1,
            "search_seconds": 0.75 * seconds,
            "post_seconds": 0.25 * seconds,
            "trials": 9,
            "cfo_trials": 9,
            "strategy": "single",
            "config_id": config_id,
            "learner": "rf",
            "validation_single": 0.6,
        }

    monkeypatch.setattr(runner, "_load_task", load)
    monkeypatch.setattr(runner, "_fit_model", fit)
    # Keep all elapsed timing measurements outside the fake fit deterministic.
    clock_values = iter(np.arange(10000) * 0.01)
    monkeypatch.setattr(runner, "perf_counter", lambda: next(clock_values))

    return {
        "task": next(task for task, (_, metric) in runner.validation.TASKS.items() if metric == "rmse"),
        "artifact": runner._smoke_portfolio(),
        "inputs": inputs,
        "targets": targets,
        "splits": splits,
        "root": tmp_path,
    }


def _run(benchmark, *, path="blocks", cases=CASES[:2], method="single", level=2, **options):
    return runner.run_block(
        benchmark["task"],
        method,
        level,
        cases=cases,
        cache=benchmark["root"] / "data",
        output=benchmark["root"] / path,
        portfolio=options.pop("portfolio", benchmark["artifact"]),
        **options,
    )


def _checkpoint(benchmark, directory="blocks"):
    return next((benchmark["root"] / directory).glob("later-*-2-single.json"))


def _reseal(row):
    row.pop("record_sha256")
    row["record_sha256"] = runner._digest(row)


def test_pairing_and_resume(benchmark):
    first = _run(benchmark, cases=CASES[:1])
    complete = _run(benchmark)
    assert complete["rows"][:1] == first["rows"]
    assert len(benchmark["inputs"]) == 2
    assert _run(benchmark) == complete
    assert len(benchmark["inputs"]) == 2
    independent = _run(benchmark, method="stack", cases=CASES[:1])
    a, b = first["rows"][0], independent["rows"][0]
    assert a["split_fingerprint"] == b["split_fingerprint"]
    assert a["target_seconds"] == b["target_seconds"]
    assert a["key"] != b["key"]
    assert (a["fold"], a["seed"]) == CASES[0]

    with pytest.raises(ValueError, match="artifact|configuration"):
        _run(benchmark, portfolio=replace(benchmark["artifact"], seed=702))
    with pytest.raises(ValueError, match="case order"):
        _run(benchmark, cases=CASES[1::-1])

    cache = _checkpoint(benchmark)
    content = cache.read_text()
    benchmark["splits"][0] = (np.arange(1, 16), np.array([0, 16, 17, 18, 19]))
    with pytest.raises(ValueError, match="split"):
        _run(benchmark)
    benchmark["splits"][0] = (np.arange(15), np.arange(15, 20))

    cache.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="record|JSON"):
        _run(benchmark)
    raw = json.loads(content)
    raw["rows"][0]["score"] = -100
    cache.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="record"):
        _run(benchmark)
    raw = json.loads(content)
    raw["rows"][1] = raw["rows"][0]
    cache.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        _run(benchmark)

    level_four = cache.with_name(cache.name.replace("-2-single", "-4-single"))
    level_four.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="identity|budget"):
        _run(benchmark, level=4)


def test_training_isolation(benchmark):
    original = _run(benchmark, path="original")
    original_trace = benchmark["inputs"][:]
    first, second = original["rows"]
    assert first["seconds"] > first["target_seconds"]
    assert first["overrun_seconds"] == pytest.approx(first["seconds"] - first["target_seconds"])
    assert second["target_seconds"] < first["target_seconds"]

    benchmark["inputs"].clear()
    benchmark["targets"][15:] = benchmark["targets"][15:][::-1]
    _run(benchmark, path="permuted", cases=CASES[:1])
    checkpoint = _checkpoint(benchmark, "permuted")
    raw = json.loads(checkpoint.read_text())
    raw["rows"][0]["score"] += 500
    raw["rows"][0]["validation_single"] = -1
    _reseal(raw["rows"][0])
    checkpoint.write_text(json.dumps(raw), encoding="utf-8")
    permuted = _run(benchmark, path="permuted")
    assert benchmark["inputs"] == original_trace
    assert permuted["rows"][1]["score"] != original["rows"][1]["score"]
    assert [(r["config_id"], r["target_seconds"], r["strategy"]) for r in original["rows"]] == [
        (r["config_id"], r["target_seconds"], r["strategy"]) for r in permuted["rows"]
    ]


def test_failed_fit_charges_time_and_keeps_training_constant(benchmark, monkeypatch):
    def fail(*args):
        raise MemoryError("training failure")

    monkeypatch.setattr(runner, "_fit_model", fail)
    row = _run(benchmark, cases=CASES[:1])["rows"][0]
    assert row["status"] == "failed"
    assert row["score"] is None
    assert row["error"]["phase"] == "fit"
    assert row["seconds"] > 0
    assert row["openml_fallback_score"] == pytest.approx(np.sqrt(np.mean((np.arange(15, 20) - 7) ** 2)))


def test_smoke_cannot_write_into_main_results(tmp_path, monkeypatch):
    main = tmp_path / "main"
    monkeypatch.setattr(runner, "MAIN_OUTPUT", main)
    with pytest.raises(ValueError, match="separate"):
        runner.run_block(-1, "hybrid", "smoke", cases=[(0, 42)], cache=tmp_path, output=main / "diagnostics")
    assert not main.exists()
