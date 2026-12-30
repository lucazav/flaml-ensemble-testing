from copy import deepcopy
from math import inf, nextafter

import pytest

from benchmarks.ablation_audit import audit_run
from benchmarks.ablation_run import configuration, expected_cases
from benchmarks.portfolio_run import record_digest
from benchmarks.run import _digest


def _seal(row):
    row["record_sha256"] = record_digest(row)


@pytest.fixture
def raw():
    config = configuration(1, smoke=True)
    rows = []
    for case in expected_cases(config):
        task_id, metric, trials = case["task_id"], case["metric"], case["trials"]
        first_score, vote_score = (0.75, 0.8) if metric == "roc_auc" else (0.25, 0.2)
        candidates = [[0, "rf", "1" * 64, 0.25], [1, "extra_tree", "2" * 64, 0.5]]
        variants = {
            f"{selector}{iterations}": {
                "score": vote_score,
                "validation": vote_score,
                "gated_score": vote_score,
                "use_vote": True,
                "trajectory": [0, 1, *([0] * (iterations - 2))],
                "positions": 2,
                "members": [[0, 1], [1, 1]],
                "selection_seconds": 0.125,
                "extra_refit_seconds": 0.25,
            }
            for selector in ("azure", "greedy", "cap")
            for iterations in (15, 40)
        }
        row = dict(
            case,
            data_fingerprint=_digest([task_id]),
            split_fingerprint=_digest([task_id, case["fold"]]),
            train_rows=192,
            test_rows=48,
            status="ok",
            n_trials=trials,
            n_starts=case["prefix"],
            n_candidates=len(candidates),
            invalid_trials=0,
            duplicate_trials=trials - len(candidates),
            inner_digest=_digest([task_id, case["fold"], case["seed"]]),
            pool_digest=_digest(candidates),
            search_seconds=0.5,
            native_refit_seconds=0.125,
            wall_fit_seconds=2.0,
            single_score=first_score,
            single_validation=first_score,
            single_id=0,
            candidates=candidates,
            refit_seconds={"1": 0.25},
            variants=variants,
        )
        _seal(row)
        rows.append(row)
    return {"configuration": config, "configuration_id": _digest(config), "rows": rows}


def test_auc_roundoff_at_upper_boundary(raw):
    row = next(row for row in raw["rows"] if row["metric"] == "roc_auc")
    above = nextafter(1.0, inf)
    for key in ("azure15", "azure40"):
        row["variants"][key]["validation"] = above
    _seal(row)
    audit_run(raw)
    assert row["variants"]["azure40"]["validation"] == above
    row["variants"]["azure40"]["validation"] = nextafter(above, inf)
    _seal(row)
    with pytest.raises(ValueError, match="validation"):
        audit_run(raw)


def test_complete_experiment_and_explicit_failure(raw):
    audit_run(raw)
    row = raw["rows"][0]
    keep = {
        *expected_cases(raw["configuration"])[0],
        "data_fingerprint",
        "split_fingerprint",
        "train_rows",
        "test_rows",
    }
    failed = {key: row[key] for key in keep} | {
        "status": "failed",
        "error": {"type": "RuntimeError", "message": "Fit failed"},
    }
    _seal(failed)
    raw["rows"][0] = failed
    audit_run(raw)
    del failed["error"]
    _seal(failed)
    with pytest.raises(ValueError, match="status"):
        audit_run(raw)


def test_audit_rejects_missing_duplicate_or_unsigned_cases(raw):
    rows = raw["rows"]
    with pytest.raises(ValueError, match="coverage"):
        audit_run(raw | {"rows": rows[:-1]})
    with pytest.raises(ValueError, match="identity"):
        audit_run(raw | {"rows": [rows[1], *rows[1:]]})
    rows[0]["single_score"] = 0.7
    with pytest.raises(ValueError, match="digest"):
        audit_run(raw)


def test_audit_verifies_the_experimental_configuration(raw):
    config = deepcopy(raw["configuration"])
    raw["configuration"]["source_sha256"] = {}
    with pytest.raises(ValueError, match="configuration"):
        audit_run(raw)
    raw["configuration_id"] = _digest(raw["configuration"])
    assert config["source_sha256"]
    with pytest.raises(ValueError, match="source"):
        audit_run(raw)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("n_trials", 14, "trial"),
        ("n_starts", 2, "start"),
        ("invalid_trials", 1, "Candidate"),
        ("candidates", [[0, "rf", "1" * 64, 0.25], [0, "rf", "2" * 64, 0.5]], "candidate"),
        ("candidates", [[0, "rf", "1" * 64, 0.25], [1, "extra_tree", "1" * 64, 0.5]], "candidate"),
        ("candidates", [[0, "lgbm", "1" * 64, 0.25], [1, "extra_tree", "2" * 64, 0.5]], "learner"),
        ("candidates", [[0, "rf", "1" * 64, 0.50], [1, "extra_tree", "2" * 64, 0.25]], "order"),
        ("single_id", 1, "winner"),
        ("search_seconds", float("inf"), "time"),
        ("wall_fit_seconds", 0.1, "time"),
        ("refit_seconds", {"1": 0.1}, "refit"),
        ("single_score", -0.5, "score"),
        ("pool_digest", "not a hash", "pool"),
    ],
)
def test_audit_rejects_inconsistent_search_payload(raw, field, value, message):
    row = raw["rows"][0]
    row[field] = value
    _seal(row)
    with pytest.raises(ValueError, match=message):
        audit_run(raw)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("gated_score", 0.4, "gated score"),
        ("use_vote", False, "Validation gate"),
        ("members", [[0, 2]], "Member counts"),
        ("trajectory", [2] * 40, "trajectory"),
        ("trajectory", [0, 1, *([1] * 38)], "trajectory"),
    ],
)
def test_audit_rejects_inconsistent_selector_payload(raw, field, value, message):
    row = raw["rows"][0]
    row["variants"]["cap40"][field] = value
    _seal(row)
    with pytest.raises(ValueError, match=message):
        audit_run(raw)


@pytest.mark.parametrize(
    ("field", "message"),
    [("data_fingerprint", "data"), ("split_fingerprint", "outer split"), ("inner_digest", "inner split")],
)
def test_audit_preserves_pairing(raw, field, message):
    row = raw["rows"][0]
    row[field] = "0" * 64
    _seal(row)
    with pytest.raises(ValueError, match=message):
        audit_run(raw)


def test_audit_checks_distinct_member_cap_across_the_full_trajectory(raw):
    row = raw["rows"][0]
    row["candidates"].extend([[2, "lgbm", "3" * 64, 0.5], [3, "rf", "4" * 64, 0.5]])
    row["n_candidates"] += 2
    row["duplicate_trials"] -= 2
    row["variants"]["cap40"]["trajectory"][16:18] = [2, 3]
    _seal(row)
    with pytest.raises(ValueError, match="member cap"):
        audit_run(raw)


def test_plateau_keeps_native_winner(raw):
    row = raw["rows"][0]
    # The loss improvement is strictly positive and within the frozen gate tolerance.
    for variant in row["variants"].values():
        variant.update(validation=0.25 - 1e-15, gated_score=row["single_score"], use_vote=False)
    _seal(row)
    audit_run(raw)
