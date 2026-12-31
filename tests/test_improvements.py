"""Checkout-only comparisons with the earlier experiments and pilot audit."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.improvements.report import OUT, audit_block
from benchmarks.specialists.selection import refine
from flaml_ensemble._capture import Fold, ValidationMetric
from flaml_ensemble._corrective import corrective_weights
from flaml_ensemble.selection import select_ensemble


def test_corrective_can_discover_and_remove_members_during_selection():
    target = np.array([1.0, -1.0])
    predictions = target + np.array([[1.0, 0.0], [0.5, -1.0], [-5.0, 10.0]])
    metric = ValidationMetric("rmse", None, 1)
    metric.folds = [Fold(target, None, None)]
    ordinary = select_ensemble(predictions, metric.score, maximize=False, iterations=3)
    original_weights = np.zeros(len(predictions))
    original_weights[list(ordinary.indices)] = ordinary.weights
    once_refined = refine(original_weights, predictions, target, "rmse", [len(target)])

    weights, diagnostics = corrective_weights(predictions, metric, iterations=3, max_candidates=3)

    assert diagnostics["trajectory"] == [0, 1, 2]
    assert diagnostics["indices"] == [1, 2]
    assert diagnostics["trace"][2]["removed"] == [0]
    assert weights == pytest.approx([0.0, 10 / 11, 1 / 11])
    assert metric.score(weights @ predictions) < 1e-6
    assert diagnostics["score"] < metric.score(once_refined @ predictions)
    assert [step["score"] for step in diagnostics["trace"]] == sorted(
        [step["score"] for step in diagnostics["trace"]], reverse=True
    )
    json.dumps(diagnostics, allow_nan=False)


@pytest.mark.parametrize("change", ["predictions", "labels", "time", "trial", "cost"])
def test_audit_rejects_inconsistent_pilot_evidence(change):
    with gzip.open(OUT / "pilot.jsonl.gz") as src:
        block = json.loads(next(src))
    manifest = json.loads(Path("results/independent/frozen.json").read_text())["manifest"]
    audit_block(block, manifest)
    details = block["details"]
    if change == "predictions":
        details["fast"]["predictions_digest"] = "unexpected"
    elif change == "labels":
        details["fast"]["exit"]["full_digest"] = "unexpected"
    elif change == "time":
        block["runs"][1]["seconds"] = 0
    elif change == "trial":
        details["ensemble"]["guidance"][0]["dispatched"] = {}
    elif change == "cost":
        details["combined"]["cost"]["chosen"]["score"] += 1
    with pytest.raises(ValueError):
        audit_block(block, manifest)
