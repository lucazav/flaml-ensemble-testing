"""Reproduce the two extreme car log losses with ordinary, fixed-trial FLAML."""

import json
from pathlib import Path

import numpy as np
from flaml import AutoML, tune
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

from .data import DEFAULT_CACHE, load_task
from .run import _digest


def main():
    folder = Path(__file__).resolve().parents[1] / "results/multiseed"
    run = json.loads((folder / "runs.json").read_text())
    config = run["configuration"]
    task_id = 359960
    X, y, splits, fingerprint = load_task(task_id, DEFAULT_CACHE)
    block = next(b for b in run["blocks"] if b["task_id"] == task_id and b["method"] == "single")
    if fingerprint != block["fingerprint"]:
        raise ValueError("Unexpected data fingerprint")
    for fold in (2, 3):
        case = next(r for r in block["rows"] if r["seed"] == 42 and r["fold"] == fold)
        train, test = splits[fold]
        settings = config["settings"]
        hp = {
            name: {
                "n_estimators": {
                    "domain": tune.lograndint(4, config["max_trees"] + 1),
                    "init_value": 4,
                    "low_cost_init_value": 4,
                }
            }
            for name in settings["estimator_list"]
        }
        model = AutoML()
        with threadpool_limits(1):
            model.fit(
                X.iloc[train].reset_index(drop=True),
                y[train],
                task="classification",
                metric="log_loss",
                seed=42,
                max_iter=case["trials"],
                ensemble=False,
                custom_hp=hp,
                **settings,
            )
            proba = model.predict_proba(X.iloc[test].reset_index(drop=True))
        score = log_loss(y[test], proba, labels=model.classes_)
        params = {k: v.item() if hasattr(v, "item") else v for k, v in model.best_config.items()}
        if _digest(params) != case["config_id"] or abs(score - case["score"]) > 1e-10:
            raise ValueError(f"Fixed-count replay differs on fold {fold}")
        columns = np.searchsorted(model.classes_, y[test])
        extreme = np.count_nonzero(proba[np.arange(len(test)), columns] < 1e-12)
        print(
            f"Fold {fold}, {case['trials']} trials, log loss {score:.6f}, "
            f"{extreme}/{len(test)} true-class probabilities below 1e-12"
        )


if __name__ == "__main__":
    main()
