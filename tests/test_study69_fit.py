import json

import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression

from benchmarks.improvements.pilot import variants
from benchmarks.study69.fit import fit

# Actual dispatched cost-three starts from the archived pilot.
STARTS = {
    "binary": "a49528ae66bd17db4a9e1774736e582d24b685c1803879b6c63ad42a09d59e6c",
    "multiclass": "8e829be98987f2497f105e4f2f02b3b69562835544fe8fe536ef2fabc8d36671",
    "regression": "2be904b8d51478da2f517c4afae0b78e2096a8913a6e0701eda4d1e1e41ad0ed",
}
METRICS = {"binary": "roc_auc", "multiclass": "log_loss", "regression": "rmse"}


def _data(kind):
    kwargs = {"n_samples": 240, "n_features": 10, "n_informative": 6, "random_state": 17}
    if kind == "regression":
        x, y = make_regression(**kwargs)
    else:
        x, y = make_classification(**kwargs, n_classes=3 if kind == "multiclass" else 2)
    return (
        {"kind": kind, "metric": METRICS[kind]},
        pd.DataFrame(x[:200]),
        y[:200],
        pd.DataFrame(x[200:]),
        y[200:],
    )


@pytest.mark.parametrize("kind", ["binary", "multiclass", "regression"])
def test_each_applicable_arm_uses_pilot_starts_at_minimum_budget(kind):
    data = _data(kind)
    arms = list(variants(data[0]["metric"], data[2]))
    if kind != "regression":
        arms.append("scaled")
    outputs = {arm: fit(arm, 3, *data, seed=42) for arm in arms}
    for arm, row in outputs.items():
        assert row["arm"] == arm
        assert row["trials"] == 3
        assert row["starts"] == STARTS[kind]
        assert row["members"] >= 1
        assert 0 < row["search"] <= row["seconds"]
        assert row["seconds"] == pytest.approx(row["search"] + row["selection"] + row["post"])
        assert row["warnings"] >= 0
        assert len(row["predictions"]) == 64
        assert row["diagnostics"]["actual_directed_trials"] == 0
        if arm in ("stack", "scaled", "ensemble", "diversity", "combined"):
            assert row["dispatch"] == row["starts"]
        else:
            assert row["dispatch"] is None
        json.dumps(row, allow_nan=False)
    assert outputs["reference"]["predictions"] == outputs["fast"]["predictions"]
    if kind != "regression":
        scaled = outputs["scaled"]["diagnostics"]["stack"]
        assert scaled["meta_learner"] == "Pipeline"
        assert scaled["passthrough"] == outputs["stack"]["diagnostics"]["stack"]["passthrough"]
        assert scaled["learners"] == outputs["stack"]["diagnostics"]["stack"]["learners"]
        assert 1 <= scaled["meta_iterations"] <= 2000
        early = outputs["fast"]["diagnostics"]["exit"]
        assert early["label_digest"] == early["full_digest"]
        assert early["possible_rows"] == early["evaluated_rows"] + early["skipped_rows"]


def test_fifteen_trials_records_directed_cost_and_resampling_evidence():
    data = _data("multiclass")
    stack = fit("stack", 15, *data, seed=42)
    combined = fit("combined", 15, *data, seed=42)
    assert stack["trials"] == combined["trials"] == 15
    assert stack["starts"] == combined["starts"] == STARTS["multiclass"]
    assert stack["dispatch"] != combined["dispatch"]
    diag = combined["diagnostics"]
    assert diag["actual_directed_trials"] == 6
    assert [event["trial_id"] for event in diag["guidance"]] == list(range(9, 15))
    assert diag["bootstrap"]["repeats"] == 20
    assert diag["corrective"]["applied"]
    assert diag["cost"]["feasible"]
    assert sum(diag["weights"]) == pytest.approx(1.0)
    json.dumps(combined, allow_nan=False)


@pytest.mark.parametrize(("kind", "arm"), [("binary", "corrective"), ("regression", "scaled")])
def test_unsupported_arms_are_rejected(kind, arm):
    with pytest.raises(ValueError, match="unavailable"):
        fit(arm, 3, *_data(kind), seed=42)


@pytest.mark.parametrize("n", [2, 97])
def test_outside_budget_is_rejected(n):
    with pytest.raises(ValueError, match="from 3 to 96"):
        fit("reference", n, *_data("binary"), seed=42)
