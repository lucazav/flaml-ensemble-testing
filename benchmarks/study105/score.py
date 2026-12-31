"""Score only the sealed trial choices. Keep one copy of each unique test prediction array."""

import csv
import json
from itertools import groupby

import numpy as np
from sklearn.preprocessing import LabelEncoder

from ..improvements.pilot import prediction_digest
from ..portfolio_run import _score_predictions
from ..run import _digest
from . import OUT
from .archive import FILES, read_tables, require, selected, sources
from .collect import fingerprint, load_all, read, same_dispatch


def target(data, fold):
    meta, _, labels, splits = data
    train, test = splits[fold]
    if meta["kind"] == "regression":
        return labels[test], None
    encoder = LabelEncoder().fit(labels[train])
    return encoder.transform(labels[test]), np.arange(len(encoder.classes_))


def vote(lib, probe):
    detail = probe["detail"]
    ids, predictions = lib["ids"], lib["test_pred"]
    if detail["selected"] == "single":
        return predictions[ids[detail["single_trial"]]]
    weights = dict(probe["weights"])
    order = list(weights)
    if detail["selected"] == "greedy":
        path = detail["greedy"]
        order = list(dict.fromkeys(path["trajectory"][: path["best_size"]]))
    # Preserve the deployment order and the weight normalization in WeightedVote.
    mass = np.asarray([weights[i] for i in order], dtype=float)
    mass /= mass.max()
    mass /= mass.sum()
    result = np.zeros_like(predictions[ids[order[0]]], dtype=float)
    for i, w in zip(order, mass, strict=True):
        result += w * predictions[ids[i]]
    if result.ndim == 2:
        result /= result.sum(axis=1, keepdims=True)
    return result


def predict(row, arm, probe):
    n = probe["trials"]
    if arm in ("stack", "blend"):
        stack = row["stack"] if n == 15 else read((*row["job"], n), "extra-stack")
        require(same_dispatch(row["library"], stack) and len(stack["trace"]) == n, "Stack trace")
        if arm == "stack":
            return stack["pred"]
        return (stack["pred"] + vote(row["library"], probe)) / 2
    return vote(row["library"], probe)


def metadata(table, panel, record, regime, arm, budget, probe):
    key, fold, seed = record["job"]
    detail = probe["detail"]
    return {
        "regime": regime,
        "panel": panel,
        "key": key,
        "name": table["name"],
        "metric": table["metric"],
        "arm": arm,
        "fold": fold,
        "seed": seed,
        "budget": budget,
        **{
            k: probe[k]
            for k in ("trials", "seconds", "search", "repeat", "selection", "post", "refits", "members")
        },
        "warnings": detail.get("stack", {}).get("warnings", 0),
        "selected": arm if arm in ("stack", "blend") else detail["selected"],
        "guard": detail.get("guard", {}).get("applied", False),
        "input": record["input"],
        "split": record["split"],
        "library": record["library"],
    }


def main():
    seal = json.loads((OUT / "lock.json").read_text())
    require(seal["sha256"] == fingerprint(FILES), "Unsealed allocation")
    panel, inventory = load_all(), sources()
    results, arrays = [], {}
    for table in read_tables():
        key = table["key"]
        for job, choices in groupby(selected(table), key=lambda s: tuple(s[0]["job"])):
            row = read(job)
            y, classes = target(panel[key], job[1])
            lib = row["library"]
            signature = _digest(lib["trace"])
            scores = {}
            for r, regime, arm, budget, probe in choices:
                require(
                    signature == r["library"]
                    and r["ids"] == lib["ids"]
                    and row["input"] == r["input"]
                    and row["split"] == r["split"]
                    and row["job"] == job
                    and row["metric"] == table["metric"],
                    "Cache mismatch",
                )
                pred = predict(row, arm, probe)
                token = prediction_digest(pred)
                if token not in scores:
                    scores[token] = _score_predictions(pred, y, table["metric"], classes)
                    arrays.setdefault(token, pred)
                entry = metadata(table, inventory[key]["panel"], r, regime, arm, budget, probe)
                results.append(entry | {"score": scores[token], "predictions": token})
    require(len(results) == 16380, "Incomplete grid")
    np.savez_compressed(OUT / "selected.npz", **arrays)
    with (OUT / "runs.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, lineterminator="\n", fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"{len(results)} scores, {len(arrays)} distinct prediction arrays")


if __name__ == "__main__":
    main()
