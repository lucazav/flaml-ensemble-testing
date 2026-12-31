import csv
import gzip
import json

import pytest

from benchmarks.study105 import CASES, diagnostics, stats


def _input(key, metric):
    baseline = 0.8 if metric == "roc_auc" else 1.0
    direction = 1 if metric == "roc_auc" else -1
    change = 0.002 if metric == "roc_auc" else 0.02
    records, runs = [], []
    for index, (fold, seed) in enumerate(CASES):
        guard_delta = (change, -change, 0, 5e-13, change / 4, 0)[index]
        repeat_delta = (change, change, -change, change, 0, 0)[index]
        stable_delta = (change, -change / 4, 0, 0, 0, 0)[index]
        scores = {
            "guard": baseline + direction * guard_delta,
            "full": baseline - direction * change if index == 2 else baseline + direction * stable_delta,
            "repeat_reg": baseline + direction * repeat_delta,
            "stable": baseline + direction * stable_delta,
        }
        repeat_optimizer = {"status": "optimization_failure" if index == 4 else "success"}
        stable_optimizer = dict(repeat_optimizer, accepted=index < 2)
        details = {
            "guard": {"guard": {"applied": index < 5}},
            "full": {"guard": {"applied": index == 2}, "optimization": stable_optimizer},
            "continuous": {"optimization": {"status": "infeasible_solution", "accepted": False}},
            "metric": {"optimization": {"status": "success", "accepted": False}},
            "regularized": {"optimization": {"status": "success", "accepted": False}},
            "repeat_reg": {"optimization": dict(repeat_optimizer, accepted=index < 4)},
            "stable": {"optimization": stable_optimizer, "stability": {"accepted": index < 2}},
        }
        probes = {}
        for arm in sorted(diagnostics.COMPARE_ARMS):
            probe = {"trials": 15, "detail": details.get(arm, {})}
            probes[arm] = {"15": probe, "20": {"trials": 20, "detail": {}}}
            score = scores.get(arm, baseline)
            runs.append(
                {
                    "regime": "trials",
                    "panel": "study69",
                    "key": key,
                    "name": key,
                    "metric": metric,
                    "arm": arm,
                    "fold": fold,
                    "seed": seed,
                    "score": score,
                    "seconds": 1.0,
                    "trials": 15,
                    "members": 1,
                    "search": 0.5,
                    "selection": 0.1,
                    "post": 0.3,
                    "repeat": 0.1,
                    "predictions": ("1" if score == baseline else "2") * 64,
                }
            )
        runs.append(dict(runs[-1], regime="time", trials=20, predictions=""))
        records.append({"job": [key, fold, seed], "probes": probes})
    return {"key": key, "metric": metric, "records": records}, runs


def _row(rows, arm, comparator, scope="all"):
    return next(
        row for row in rows if (row["arm"], row["comparator"], row["scope"]) == (arm, comparator, scope)
    )


def test_decisions_count_only_triggered_cases_and_match_score_direction():
    auc_plan, auc_runs = _input("auc", "roc_auc")
    loss_plan, loss_runs = _input("loss", "log_loss")
    rows = diagnostics.summarize([auc_plan, loss_plan], auc_runs + loss_runs)
    assert len(rows) == 32

    guard = _row(rows, "guard", "fast")
    assert (guard["cases"], guard["opportunity_cases"], guard["decision_cases"]) == (12, 12, 10)
    assert (guard["identical_predictions"], guard["changed_predictions"]) == (2, 8)
    assert (guard["test_wins"], guard["test_ties"], guard["test_losses"]) == (4, 4, 2)
    assert (guard["practical_wins"], guard["practical_ties"], guard["practical_losses"]) == (2, 6, 2)
    assert _row(rows, "guard", "fast", scope="roc_auc")["test_wins"] == 2
    assert _row(rows, "guard", "fast", scope="log_loss")["test_wins"] == 2
    assert _row(rows, "guard", "fast", scope="rmse")["cases"] == 0

    full = _row(rows, "full", "stable")
    assert (full["decision_cases"], full["test_losses"], full["optimizer_failures"]) == (2, 2, 2)

    accepted = _row(rows, "stable", "repeated")
    assert accepted["optimizer_attempts"] == 12
    assert (accepted["decision_cases"], accepted["test_wins"], accepted["test_losses"]) == (4, 2, 2)
    assert (accepted["practical_wins"], accepted["practical_ties"], accepted["practical_losses"]) == (2, 2, 0)

    veto = _row(rows, "stable", "repeat_reg")
    assert (veto["cases"], veto["opportunity_cases"], veto["decision_cases"]) == (12, 8, 4)
    assert (veto["practical_wins"], veto["practical_losses"], veto["optimizer_failures"]) == (2, 2, 2)

    failed = _row(rows, "continuous", "fast")
    assert (failed["optimizer_attempts"], failed["optimizer_failures"], failed["decision_cases"]) == (
        12,
        12,
        0,
    )


def test_cli_replays_gzip_plans_and_runs_csv(tmp_path):
    plan, rows = _input("sample", "rmse")
    plans = tmp_path / "synthetic.jsonl.gz"
    runs = tmp_path / "synthetic.csv"
    out = tmp_path / "output"
    with gzip.open(plans, "wt", encoding="utf-8") as handle:
        handle.write(json.dumps(plan) + "\n")
    with runs.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=(*stats.RUN_FIELDS, "predictions"))
        writer.writeheader()
        writer.writerows(rows)

    diagnostics.main(["--plans", str(plans), "--runs", str(runs), "--out", str(out)])

    with (out / "decisions.csv").open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    guard = _row(records, "guard", "fast", scope="rmse")
    assert guard["decision_cases"] == "5"
    assert guard["test_ties"] == "2"
    assert guard["practical_ties"] == "3"


def test_missing_fixed_trial_counterpart_fails_loudly():
    plan, rows = _input("sample", "rmse")
    with pytest.raises(ValueError, match="Missing fixed-trial timing probe or run"):
        diagnostics.summarize([plan], rows[1:])
    with pytest.raises(ValueError, match="Duplicate fixed-trial run"):
        diagnostics.summarize([plan], [*rows, rows[0]])
