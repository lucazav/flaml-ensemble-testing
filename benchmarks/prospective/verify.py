"""Audit the sealed choices and independently recalculate metrics from the prediction archive."""

import argparse
import csv
from math import isclose

from sklearn.metrics import log_loss, roc_auc_score, root_mean_squared_error

from ..adaptive.select import shortlist
from ..shortlist.allocate import initial
from ..study105 import collect
from ..study105.archive import require
from ..study105.score import target
from . import OUT
from .archive import SEAL, arrays, tables, validate
from .fit import LIBRARY
from .panel import load, read
from .score import entries


def reselect():
    """Use only the original local fit cache for this optional additional check."""
    total = 0
    for table in tables():
        for r in table["records"]:
            lib = collect.read(tuple(r["job"]), LIBRARY)["library"]
            for p in r["probes"]["adaptive"].values():
                n = p["trials"]
                keep, diagnostics = shortlist("adaptive", table["metric"], initial(lib, n), lib["times"][:n])
                require(keep == p["shortlist"] and diagnostics == p["screen"], "Different candidate list")
                total += 1
    return total


def check_scores(panel):
    archive = arrays()
    with (OUT / "runs.csv").open(newline="", encoding="utf-8") as handle:
        runs = list(csv.DictReader(handle))
    expected = (row for t in tables() for row in entries(t))
    for raw, entry in zip(runs, expected, strict=True):
        require(all(raw[k] == str(value) for k, value in entry.items()), "Score outside sealed plan")
        y, classes = target(panel[entry["key"]], entry["fold"])
        pred = archive[entry["predictions"]]
        if entry["metric"] == "roc_auc":
            actual = roc_auc_score(y, pred[:, 1])
        elif entry["metric"] == "log_loss":
            actual = log_loss(y, pred, labels=classes)
        else:
            actual = root_mean_squared_error(y, pred)
        require(isclose(actual, float(raw["score"]), abs_tol=1e-12, rel_tol=0), "Score differs")
    return len(runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reselect", action="store_true")
    args = parser.parse_args()
    require(validate() == read(SEAL), "Sealed choices changed")
    result = {
        "verified_scores": check_scores(load()),
        "sha256": collect.fingerprint(
            [
                SEAL,
                *(OUT / f"{stem}.csv" for stem in ("runs", "comparisons", "datasets", "seeds", "resources")),
            ]
        ),
    }
    collect.lock(OUT / "audit.json", result)
    print(result)
    if args.reselect:
        print(reselect(), "adaptive shortlists reconstructed from local holdout predictions")


if __name__ == "__main__":
    main()
