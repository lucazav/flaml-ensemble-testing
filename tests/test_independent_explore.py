"""Offline comparisons expose complete fits, the timing check and every search seed."""

import json

import pandas as pd
import pytest

from benchmarks import independent_explore as explore


def test_explorer_pairs_only_complete_scores_and_escapes_source_text(tmp_path):
    name = "A </script> task"
    manifest = {
        "b01": {
            "name": name,
            "metric": "roc_auc",
            "rows": 200,
            "features": 8,
            "test_rows_with_train_match": 101,
        }
    }
    (tmp_path / "frozen.json").write_text(json.dumps({"manifest": manifest}))
    record = {
        "level": "n15",
        "key": "b01",
        "seconds": 0.71234,
        "score": 0.8,
        "seed_42": 0.78,
        "seed_137": 0.79,
        "seed_2026": 0.83,
        "trials": 15,
        "ok": 30,
    }
    pd.DataFrame([record | {"arm": "A"}, record | {"arm": "B", "ok": 29, "score": None}]).to_csv(
        tmp_path / "tasks.csv", index=False
    )
    panel = explore.dataset(tmp_path)
    assert panel["b01"]["name"] == name
    assert panel["b01"]["values"]["n15"] == {"A": [0.71234, 15, 0.8, 0.78, 0.79, 0.83]}
    assert name not in explore.render(panel)
    with pytest.raises(ValueError, match="Duplicate"):
        pd.DataFrame([record | {"arm": "A"}] * 2).to_csv(tmp_path / "tasks.csv", index=False)
        explore.dataset(tmp_path)
