"""Verify every prefix, selected run and prediction digest, optionally recomputing test scores."""

import argparse
import csv
import json
from collections import Counter
from math import isclose

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score, root_mean_squared_error

from ..improvements.pilot import prediction_digest
from ..run import _write_json
from . import OUT
from .archive import read_tables, require, selected, sources, validate
from .collect import fingerprint, load_all
from .score import metadata, target
from .stats import read_runs


def previous(rows):
    by_id = {(r["key"], r["fold"], r["seed"], r["arm"]): r for r in rows if r["regime"] == "trials"}
    results = {}
    for panel in ("study69", "confirm"):
        counts = Counter()
        with (OUT.parent / panel / "runs.csv").open(newline="", encoding="utf-8") as handle:
            for r in csv.DictReader(handle):
                arm = r["arm"]
                if r["regime"] != "trials" or arm not in ("stack", "fast"):
                    continue
                new = by_id[r["key"], int(r["fold"]), int(r["seed"]), arm]
                counts[arm + "_cases"] += 1
                counts[arm + "_score_match"] += int(
                    isclose(float(r["score"]), new["score"], abs_tol=1e-12, rel_tol=0)
                )
                counts[arm + "_digest_match"] += int(new["predictions"] == r["predictions"])
        results[panel] = dict(counts)
    return results


def check_scores(rows, recompute):
    panel = load_all() if recompute else None
    with np.load(OUT / "selected.npz", allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    require(set(arrays) == {r["predictions"] for r in rows}, "Prediction inventory mismatch")
    for token, p in arrays.items():
        require(prediction_digest(p) == token and np.isfinite(p).all(), "Corrupt predictions")
    checked, fixed = {}, {}
    for r in rows:
        key, fold, seed, arm = (r[f] for f in ("key", "fold", "seed", "arm"))
        token = r["predictions"]
        if r["regime"] == "trials":
            fixed[key, fold, seed, arm] = token
        if not recompute:
            continue
        identity = key, fold, token
        if identity not in checked:
            y, _ = target(panel[key], fold)
            p = arrays[token]
            if r["metric"] == "rmse":
                value = root_mean_squared_error(y, p)
            elif r["metric"] == "roc_auc":
                value = roc_auc_score(y, p[:, 1])
            else:
                value = log_loss(y, p, labels=np.arange(p.shape[1]))
            checked[identity] = float(value)
        require(isclose(checked[identity], r["score"], rel_tol=0, abs_tol=1e-12), "Test score mismatch")
    matches = sum(token == fixed[k, f, s, "original"] for (k, f, s, a), token in fixed.items() if a == "fast")
    require(matches == 630, "Different predictions between original and accelerated")
    return {
        "unique_arrays": len(arrays),
        "equal_original_fast_predictions": matches,
        "recomputed_scores": len(rows) if recompute else 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    require(validate() == json.loads((OUT / "lock.json").read_text()), "Timing seal has changed")
    rows = read_runs()
    inventory = sources()
    expected = (metadata(t, inventory[t["key"]]["panel"], *s) for t in read_tables() for s in selected(t))
    for r, e in zip(rows, expected, strict=True):
        require(all(str(r[k]) == str(v) for k, v in e.items()), "Row and sealed plan disagree")
    require(len(rows) == 16380, "Unexpected run count")
    result = {
        "sha256": fingerprint([OUT / "runs.csv", OUT / "selected.npz", OUT / "lock.json"]),
        "selected_rows": len(rows),
        "previous": previous(rows),
        **check_scores(rows, args.recompute),
    }
    if args.recompute:
        _write_json(OUT / "audit.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
