"""Verify suite membership, official folds and repeated feature vectors."""

import argparse
import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import data
from .validation import OUTPUT, PANEL, SOURCES, check_panel


def repeated_inputs(X, splits):
    """Count test rows with a full feature match in the corresponding training partition."""
    groups = X.groupby(list(X.columns), dropna=False, observed=True).ngroup().to_numpy()
    return sum(int(np.isin(groups[test], groups[train]).sum()) for train, test in splits.values())


def _suite(content, suite_id):
    study = json.loads(content)["study"]
    if int(study["id"]) != suite_id or study["main_entity_type"] != "task":
        raise ValueError(f"Expected OpenML task suite {suite_id}")
    return {int(t) for t in study["tasks"]["task_id"]}


def audit(cache_dir):
    check_panel(data._MANIFEST)
    suites = {
        int(s): data._read_source(
            cache_dir / f"suite_{s}.json",
            f"{data._API}/study/{s}",
            lambda content, sid=int(s): _suite(content, sid),
        )
        for s in PANEL["suites"]
    }
    records = []
    with patch.dict(data._SOURCES, SOURCES):
        for task, source in SOURCES.items():
            suite = source["suite_id"]
            if task not in suites[suite]:
                raise ValueError(f"Task {task} not found in suite {suite}")
            X, y, splits, fingerprint = data.load_task(task, cache_dir)
            if source["target"] in X.columns:
                raise ValueError("Target column still present")
            if source["metric"] != "rmse" and any(set(y[i]) != set(y[j]) for i, j in splits.values()):
                raise ValueError(f"Missing classification labels in a partition of {task}")
            records.append(
                {
                    "suite_id": suite,
                    "task_id": task,
                    "name": source["name"],
                    "rows": len(X),
                    "features": X.shape[1],
                    "missing_cells": int(X.isna().sum().sum()),
                    "folds": len(splits),
                    "test_rows_with_train_feature_match": repeated_inputs(X, splits),
                    "fingerprint": fingerprint,
                }
            )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=data.DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=OUTPUT / "data_checks.csv")
    args = parser.parse_args()
    records = audit(args.cache)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(f"Verified {len(records)} tasks and {sum(r['folds'] for r in records)} official folds")


if __name__ == "__main__":
    main()
