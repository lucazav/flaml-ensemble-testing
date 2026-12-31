"""Replay every allocation and optionally compute all 28,980 scores from the three prediction archives."""

import argparse
import csv
import json
from math import isclose

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score, root_mean_squared_error

from ..improvements.pilot import prediction_digest
from ..run import _write_json
from ..shortlist import NEW as SHORT_ARMS
from ..shortlist import OUT as SHORT
from ..study105 import ARMS as OLD_ARMS
from ..study105 import OUT as OLD
from ..study105.archive import require, sources
from ..study105.collect import fingerprint, load_all
from ..study105.score import metadata, target
from . import NEW, OUT
from .archive import read_tables, selected, validate
from .score import historical


def check_scores(rows, panel):
    recorded = set()
    counts = {}
    for folder, arms in ((OLD, OLD_ARMS), (SHORT, SHORT_ARMS), (OUT, NEW)):
        group = [r for r in rows if r["arm"] in arms]
        with np.load(folder / "selected.npz", allow_pickle=False) as archive:
            arrays = {k: archive[k] for k in archive.files}
        require(set(arrays) == {r["predictions"] for r in group}, "Array inventory")
        counts[folder.name] = len(arrays)
        for token, pred in arrays.items():
            require(token == prediction_digest(pred) and np.isfinite(pred).all(), "Corrupt predictions")
        scores = {}
        for row in group:
            case = row["key"], int(row["fold"]), int(row["seed"]), row["arm"], row["regime"]
            require(case not in recorded, "Duplicate case")
            recorded.add(case)
            if panel is None:
                continue
            key, fold, *_ = case
            token = row["predictions"]
            marker = key, fold, token
            if marker not in scores:
                y, classes = target(panel[key], fold)
                p = arrays[token]
                if row["metric"] == "roc_auc":
                    v = roc_auc_score(y, p[:, 1])
                elif row["metric"] == "log_loss":
                    v = log_loss(y, p, labels=classes)
                else:
                    v = root_mean_squared_error(y, p)
                scores[marker] = float(v)
            require(isclose(float(row["score"]), scores[marker], abs_tol=1e-12, rel_tol=0), "Score differs")
    return counts


def reselect():
    """Recalculate all screening decisions from local training-only validation caches."""
    from ..shortlist.allocate import initial
    from ..study105.collect import read
    from .select import shortlist

    count = 0
    for table in read_tables():
        for r in table["records"]:
            lib = read(tuple(r["job"]))["library"]
            for arm, probes in r["probes"].items():
                for p in probes.values():
                    n = p["trials"]
                    indices, certificate = shortlist(arm, table["metric"], initial(lib, n), lib["times"][:n])
                    require(
                        indices == p["shortlist"] and certificate == p["screen"],
                        "Unreproducible screening decision",
                    )
                    count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--reselect", action="store_true")
    args = parser.parse_args()
    require(validate() == json.loads((OUT / "lock.json").read_text()), "Allocation changed")
    with (OUT / "runs.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 28980 and rows[:22680] == historical(), "Grid or controls changed")
    inventory = sources()
    expected = (metadata(t, inventory[t["key"]]["panel"], *s) for t in read_tables() for s in selected(t))
    for row, entry in zip(rows[22680:], expected, strict=True):
        require(all(row[k] == str(v) for k, v in entry.items()), "Record outside sealed plan")
    counts = check_scores(rows, load_all() if args.recompute else None)
    audit = {
        "selected": len(rows),
        "controls": 22680,
        "new": 6300,
        "arrays": counts,
        "recomputed_scores": len(rows) if args.recompute else 0,
        "sha256": fingerprint(
            (
                OUT / "lock.json",
                OUT / "runs.csv",
                OUT / "selected.npz",
                OLD / "audit.json",
                SHORT / "audit.json",
            )
        ),
    }
    if args.reselect:
        print(f"Reproduced {reselect()} screening choices from the local cache")
    if args.recompute:
        _write_json(OUT / "audit.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
