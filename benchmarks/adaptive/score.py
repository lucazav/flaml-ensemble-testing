"""Combine frozen controls and new test predictions after the cost-only allocation has been sealed."""

import csv
import json
from itertools import groupby

import numpy as np

from ..improvements.pilot import prediction_digest
from ..portfolio_run import _score_predictions
from ..run import _digest
from ..shortlist import OUT as OLD
from ..study105.archive import require, sources
from ..study105.collect import fingerprint, load_all, read
from ..study105.score import metadata, target, vote
from . import OUT
from .archive import FILES, read_tables, selected


def historical():
    hashes = json.loads((OLD / "audit.json").read_text())["sha256"]
    require(fingerprint(hashes) == hashes, "Controls changed")
    with (OLD / "runs.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main():
    require(json.loads((OUT / "lock.json").read_text())["sha256"] == fingerprint(FILES), "Unsealed plans")
    rows = historical()
    require(len(rows) == 22680, "Missing earlier runs")
    data, inventory = load_all(), sources()
    arrays = {}
    for table in read_tables():
        key = table["key"]
        for job, choices in groupby(selected(table), key=lambda p: tuple(p[0]["job"])):
            cache = read(job)
            y, classes = target(data[key], job[1])
            lib = cache["library"]
            trace = _digest(lib["trace"])
            for r, regime, arm, budget, probe in choices:
                require(
                    cache["job"] == job
                    and trace == r["library"]
                    and r["input"] == cache["input"]
                    and r["split"] == cache["split"]
                    and table["metric"] == cache["metric"],
                    "Search mismatch",
                )
                pred = vote(lib, probe)
                token = prediction_digest(pred)
                score = _score_predictions(pred, y, table["metric"], classes)
                arrays.setdefault(token, pred)
                row = metadata(table, inventory[key]["panel"], r, regime, arm, budget, probe)
                rows.append(row | {"predictions": token, "score": score})
    require(len(rows) == 28980, "Incomplete scores")
    np.savez_compressed(OUT / "selected.npz", **arrays)
    with (OUT / "runs.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} selected scores, {len(arrays)} distinct new prediction arrays")


if __name__ == "__main__":
    main()
