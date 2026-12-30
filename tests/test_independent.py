"""Protocol invariants for the independent panel."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression

from benchmarks import independent_data as data
from benchmarks import independent_fit as fit
from benchmarks import independent_run as runner


def sample(kind="binary"):
    if kind == "regression":
        X, y = make_regression(n_samples=240, n_features=8, random_state=8)
    else:
        X, y = make_classification(
            n_samples=240,
            n_features=8,
            n_informative=6,
            n_classes=2 if kind == "binary" else 3,
            random_state=8,
        )
    meta = {
        "name": "Fixture",
        "origin": "test/synthetic",
        "url": "https://example.org",
        "data_url": "https://example.org/table",
        "data_sha256": "a" * 64,
        "target": "y",
    }
    return data.prepare("fixture", kind, meta, pd.DataFrame(X), y, None)


@pytest.mark.parametrize("kind", ["binary", "multiclass", "regression"])
def test_split_hash_and_coverage(kind):
    info, _X, _y, folds = sample(kind)
    assert info["folds"] == sample(kind)[0]["folds"]
    assert sorted(np.concatenate([test for train, test in folds.values()])) == list(range(240))
    assert all(len(set(train).intersection(test)) == 0 for train, test in folds.values())


def test_overlapping_split_is_rejected():
    meta, X, y, folds = sample()
    folds[0][0][0] = folds[0][1][0]
    with pytest.raises(ValueError, match="partition"):
        data.prepare("fixture", "binary", meta, X, y, folds)


def test_preserve_source_columns_but_supply_safe_names_to_lightgbm():
    meta, X, y, folds = sample()
    X.columns = [f"f {i}:" for i in range(X.shape[1])]
    info, safe, _, _ = data.prepare("fixture", "binary", meta, X, y, folds)
    assert safe.columns.str.fullmatch(r"x[0-9]+").all()
    assert info["source_features"] == list(X.columns)
    np.testing.assert_array_equal(safe.to_numpy(), X.to_numpy())


def test_same_content_rejected_across_names_and_row_orders():
    meta, X, y, _folds = sample()
    other = meta | {"name": "renamed", "origin": "another", "data_sha256": "b" * 64}
    next_info, *_ = data.prepare("x2", "binary", other, X.iloc[::-1], y[::-1], None)
    with pytest.raises(ValueError, match="duplicate"):
        data.unique([meta, next_info])


@pytest.mark.parametrize("kind,charge", [("binary", 6), ("multiclass", 8), ("regression", 8)])
def test_advisor_spends_real_pilot_trials(kind, charge):
    meta, X, y, folds = sample(kind)
    train, _ = folds[0]
    choice = fit.select(X.iloc[train].reset_index(drop=True), y[train], kind)
    assert choice["status"] == "ok"
    assert choice["trials"] == charge * 36
    assert len(choice["runs"]) == choice["trials"] // 8
    assert choice["seconds"] >= sum(row["fit_s"] for row in choice["runs"])
    row = fit.case(meta, X, y, folds[0], "I", "n15", 42, None, choice, [])
    assert row["status"] == "ok"
    assert row["trials"] == 15
    assert row["model_trials"] == 15 - charge
    assert row["seconds"] == pytest.approx(row["model_seconds"] + choice["seconds"] / 36)


@pytest.mark.parametrize("arm", list("ABCDEFG"))
def test_fixed_trial_procedures_and_resource_probes(arm):
    meta, X, y, folds = sample()
    row = fit.case(meta, X, y, folds[0], arm, "n15", 42, None, None, [])
    assert row["status"] == "ok", row
    assert 0 <= row["score"] <= 1
    assert row["trials"] == row["model_trials"] == 15
    assert row["peak_rss"] > 0 and row["model_bytes"] > 0
    assert all(row[f"ms_{n}"] > 0 for n in (1, 100, 1000))
    assert row["starts"] == {"D": 3, "E": 3, "F": 6, "G": 3}.get(arm, 0)
    if arm in "CDEF":
        assert row["auto_score"] in (row["score"], row["single_score"])
    if arm == "G":
        assert row["members"] <= 3


def test_advisor_times_and_unavailable_budget():
    meta, X, y, folds = sample()
    plan = fit.calibrate(meta, X, y, folds)
    choice = {"choice": "three", "status": "ok", "trials": 216, "seconds": plan["base"] * 2}
    full = fit.case(meta, X, y, folds[0], "J", "t1", 42, plan, choice, [])
    assert full["status"] == "infeasible"
    assert full["seconds"] == choice["seconds"]
    assert "score" not in full
    amortized = fit.case(meta, X, y, folds[0], "I", "t1", 42, plan, choice, [])
    assert amortized["status"] == "ok"
    assert amortized["procedure"] == "E"
    assert amortized["target"] == plan["base"]
    assert amortized["seconds"] == pytest.approx(amortized["model_seconds"] + choice["seconds"] / 36)


def test_job_count_never_charges_a_second_search_for_task_rule():
    plan = {f"x{i}": {"base": 0.3} for i in range(60)}
    jobs = list(runner.schedule(plan))
    assert len(set(jobs)) == 3600
    assert all(arm != "H" and (arm != "J" or level.startswith("t")) for key, level, arm in jobs)


def test_prior_overrun_can_exhaust_the_next_adjusted_allowance():
    meta, X, y, folds = sample()
    choice = {"status": "ok", "choice": "single", "trials": 216, "seconds": 0.9}
    row = fit.case(
        meta, X, y, folds[0], "J", "t1", 42, {"base": 1.0, "pilot": {}}, choice, [{"seconds": 1.6}]
    )
    assert row["target"] == pytest.approx(0.8)
    assert row["status"] == "infeasible"


def test_resume_verifies_record_and_configuration(tmp_path):
    task = sample()
    ctx = {"fixture": task}
    key = ("fixture", "n15", "F")
    plans = {"fixture": {"base": 0.4, "pilot": dict.fromkeys(("single", "stack", "selection", "refit"), 0.1)}}
    runner.install(ctx, tmp_path, "id1", plans, {})
    record = runner.block(key, count=1)
    assert record["ok"] == 1
    path = tmp_path / "n15" / "fixture-F.json"
    first = path.read_bytes()
    runner.block(key, count=1)
    assert path.read_bytes() == first
    runner.install(ctx, tmp_path, "id2", plans, {})
    with pytest.raises(ValueError, match="checkpoint"):
        runner.block(key, count=1)
    runner.install(ctx, tmp_path, "id1", plans, {})
    path.write_bytes(first.replace(b'"trials":15', b'"trials":16'))
    with pytest.raises(ValueError, match="checkpoint"):
        runner.block(key, count=1)
