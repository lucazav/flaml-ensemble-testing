"""Small synthetic checks for the independent classification comparison."""

import pytest

from benchmarks.confirm import analysis, runner
from benchmarks.study69 import stats


def clocks():
    manifest = {
        "d": {
            "input_sha256": "input",
            "name": "demo",
            "metric": "log_loss",
            "folds": [{"sha256": str(i)} for i in range(10)],
        }
    }
    records = {}
    for arm in runner.ARMS:
        for fold, seed in runner.CASES:
            job = ("d", fold, seed, arm, 15)
            records[job] = {
                "key": "d",
                "fold": fold,
                "seed": seed,
                "arm": arm,
                "trials": 15,
                "input": "input",
                "split": str(fold),
                "version": "v",
                "metric": "log_loss",
                "name": "demo",
                "starts": "starts",
                "dispatch": "same",
                "seconds": 1.0,
                "search": 0.6,
                "selection": 0.1,
                "post": 0.3,
            }
    return records, manifest


def test_replay_does_not_read_predictions():
    records, manifest = clocks()
    plans = runner.reconstruct(records, manifest, "v")
    assert len(list(runner.selected(plans))) == 36
    for row in records.values():
        row["predictions"] = "another digest"
    assert runner.reconstruct(records, manifest, "v") == plans


@pytest.mark.parametrize("field", ["starts", "split", "dispatch", "score", "version", "metric"])
def test_replay_rejects_mismatches_and_premature_scores(field):
    records, manifest = clocks()
    records["d", 0, 42, "scaled", 15][field] = "changed"
    with pytest.raises(ValueError):
        runner.reconstruct(records, manifest, "v")


def synthetic_pairs():
    records, _ = clocks()
    observations = []
    for regime in ("time", "trials"):
        for i in range(12):
            for row in records.values():
                observations.append(
                    row
                    | {
                        "key": str(i),
                        "regime": regime,
                        "warnings": 0,
                        "members": 2,
                        "score": 0.5 if row["arm"] == "fast" else 0.52 + i * 0.002,
                    }
                )
    pairs, _ = stats._dataset_pairs(*stats._group_runs(observations))
    return [p for p in pairs if p["arm"] in runner.ARMS and p["comparator"] in runner.ARMS]


def test_four_paired_raw_loss_tests():
    summaries = analysis.compare(synthetic_pairs())
    primary = [r for r in summaries if r["holm_p"] is not None]
    assert len(primary) == 4
    for row in primary:
        assert row["tasks"] == 12 and row["wins"] == 12 and row["superiority"]
        assert row["mean_improvement"] == pytest.approx(0.031)
        assert row["net_win_rate_ci95_low"] == 1
        assert row["holm_p"] == pytest.approx(4 * 2 / 2**12)


def test_timing_miss_excludes_superiority():
    pairs = synthetic_pairs()
    next(p for p in pairs if p["regime"] == "time" and p["arm"] == "fast")["matched_time"] = False
    summaries = analysis.compare(pairs)
    miss = [r for r in summaries if r["coverage"] < 1 and r["holm_p"] is not None]
    assert len(miss) == 1 and miss[0]["tasks"] == 11 and not miss[0]["superiority"]


def test_seal_binds_allocation_to_clocks(tmp_path, monkeypatch):
    import json

    import numpy as np

    from benchmarks.confirm.panel import sha

    records, manifest = clocks()
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"manifest": manifest}))
    storage = tmp_path / sha(lock)
    storage.mkdir()
    monkeypatch.setattr(runner, "LOCK", lock)
    monkeypatch.setattr(runner, "PROBES", tmp_path / "raw.gz")
    monkeypatch.setattr(runner, "SCHEDULE", tmp_path / "plan.json")
    monkeypatch.setattr(runner, "STORAGE", storage)
    for job, row in records.items():
        pred = np.array([[0.2, 0.8]])
        np.save(runner.path_for(job).with_suffix(".npy"), pred, allow_pickle=False)
        runner.path_for(job).write_text(
            json.dumps(row | {"version": storage.name, "predictions": runner.prediction_digest(pred)})
        )
    runner.seal()
    plans, measured = runner.audit()
    assert len(measured) == 18 and {k for _, k in runner.selected(plans)} == records.keys()
    obj = runner.read(runner.SCHEDULE)
    obj["plans"]["d"]["fast"]["trials"][0] = 14
    runner.SCHEDULE.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="replay"):
        runner.audit()
    runner.PROBES.write_bytes(b"edited")
    with pytest.raises(ValueError, match="changed"):
        runner.audit()
