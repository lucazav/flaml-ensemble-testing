"""Reproduce the schedule, validate its clocks and seal all selected predictions before scoring."""

import gzip
import json
from collections import Counter
from itertools import pairwise
from math import fsum, isclose, isfinite

import numpy as np

from ..adaptive.archive import check_probe as check_adaptive
from ..improvements.pilot import prediction_digest
from ..run import _digest
from ..study69.stats import _write_csv
from ..study105.archive import check_probe, require
from ..study105.collect import fingerprint, lock
from ..study105.schedule import gap
from . import CACHE, CASES, OUT, arms
from .fit import allocate, choices
from .panel import FROZEN, identity, read

PLANS = OUT / "plans.jsonl.gz"
PREDICTIONS = OUT / "selected.npz"
SEAL = OUT / "lock.json"
FILES = (FROZEN, PLANS, PREDICTIONS, OUT / "sources.csv")


def tables():
    with gzip.open(PLANS, "rt", encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def validate_case(r, metric, case, meta, budget):
    key, fold, _ = case
    require(
        tuple(r["job"]) == case
        and r["input"] == meta["input_sha256"]
        and r["split"] == meta["folds"][fold]["sha256"],
        f"Wrong case {key}",
    )
    require(len(set(r["splits"])) == len(set(r["split_seeds"])) == 2, "Additional holdouts")
    require(
        r["library"] == _digest(r["trace"])
        and r["ids"] == [_digest([name, config]) for name, _, config in r["trace"]],
        "Trial IDs",
    )
    require(
        15 <= len(r["times"]) == len(r["ids"]) == len(r["losses"]) <= 144
        and r["times"][0] > 0
        and all(a < b for a, b in pairwise(r["times"])),
        "Trial clocks",
    )
    require(set(r["ids"]) == set(r["refit"]) and min(r["refit"].values()) > 0, "Full fits")
    require(
        set(r["probes"]) == set(arms(metric)) and r["preparation"] > 0 and min(r["additional"].values()) > 0,
        "Missing probes",
    )
    require(budget == r["probes"]["stack"]["15"]["seconds"], "Reference time")
    a, b = (r["probes"][arm]["15"] for arm in ("original", "fast"))
    require(
        a["weights"] == b["weights"]
        and a["detail"]["greedy"]["trajectory"] == b["detail"]["greedy"]["trajectory"],
        "Reference and accelerated votes differ",
    )
    repeated = max(map(int, r["probes"]["repeated"]))
    times = [
        r["preparation"] + fsum(r["additional"][str(j)] for j in range(i)) for i in range(1, repeated + 1)
    ]
    used = set(range(repeated))
    for arm, probes in r["probes"].items():
        for prefix, p in probes.items():
            n = int(prefix)
            require(n == p["trials"] and 3 <= n <= len(r["ids"]), "Invalid prefix")
            if arm == "adaptive":
                used.update(check_adaptive(arm, n, p, r | {"times": r["additional"]}, r))
            elif arm == "scaled":
                stack = p["detail"]["stack"]
                require(
                    stack["meta_learner"] == "Pipeline"
                    and 0 < stack["meta_iterations"] <= 2000
                    and not p["weights"]
                    and p["members"] == len(stack["learners"])
                    and 0 < p["search"] < p["seconds"]
                    and isclose(p["seconds"], p["search"] + p["post"])
                    and p["selection"] == p["refits"] == p["repeat"] == 0,
                    "Scaled stack",
                )
            else:
                check_probe(p, arm, n, r | {"repeat_times": times})
    require(used == set(map(int, r["additional"])), "Unexpected repeat fits")


def check_table(t, meta):
    key, metric = t["key"], t["metric"]
    require((key, metric, t["name"]) == (meta["key"], meta["metric"], meta["name"]), "Dataset identity")
    require(set(t["selected"]) == set(arms(metric)), "Method coverage")
    for case, r, budget in zip(CASES, t["records"], t["budgets"], strict=True):
        validate_case(r, metric, (key, *case), meta, budget)
    for arm, expected in t["selected"].items():
        require(allocate(arm, t["budgets"], t["records"], None) == expected, "Allocation changed")


def arrays():
    with np.load(PREDICTIONS, allow_pickle=False) as data:
        return {token: data[token] for token in data.files}


def validate():
    frozen = read(FROZEN)
    require(frozen["code"] == identity(), "Environment or frozen files changed")
    predictions = arrays()
    counts = Counter()
    seen = set()
    gaps = {}
    totals, classifier_totals = Counter(), Counter()
    for (key, meta), t in zip(sorted(frozen["manifest"].items()), tables(), strict=True):
        check_table(t, meta)
        seconds = {arm: fsum(sel["seconds"]) for arm, sel in t["selected"].items()}
        gaps[key] = gap(max(seconds.values()), min(seconds.values()))
        totals.update({arm: s for arm, s in seconds.items() if arm != "scaled"})
        if t["metric"] != "rmse":
            classifier_totals.update(seconds)
        for r in t["records"]:
            counts.update(
                cases=1,
                library_trials=len(r["trace"]),
                unique_full_fits=len(r["refit"]),
                extra_validation_fits=2 * len(r["additional"]),
                probes=sum(map(len, r["probes"].values())),
                equal_vote_paths=1,
                scaled_stack_fits=len(r["probes"].get("scaled", {})),
            )
        for _, r, regime, arm, p in choices(t):
            token = p["prediction"]
            pred = predictions[token]
            shape = (meta["folds"][r["job"][1]]["test"],)
            if t["metric"] != "rmse":
                shape += (meta["classes"],)
            require(
                pred.shape == shape
                and token == prediction_digest(pred)
                and np.isfinite(pred).all()
                and isfinite(p["seconds"]),
                "Prediction mismatch",
            )
            seen.add(token)
            counts["selected"] += 1
    require(seen == set(predictions) and len(gaps) == 50, "Prediction archive or dataset coverage")
    return {
        "sha256": fingerprint(FILES),
        "counts": dict(counts),
        "arrays": len(seen),
        "worst_task": max(gaps, key=gaps.get),
        "worst_spread": max(gaps.values()),
        "over_5pct": [k for k, g in gaps.items() if g > 0.05],
        "common_totals": dict(totals),
        "classification_totals": dict(classifier_totals),
    }


def seal():
    frozen = read(FROZEN)
    require(read(CACHE / "identity.json")["inputs"] == _digest(frozen), "Different timing cache")
    sources, predictions = [], {}
    with gzip.GzipFile(filename=PLANS, mode="wb", mtime=0) as out:
        for key, meta in sorted(frozen["manifest"].items()):
            sources.append(
                {
                    k: meta[k]
                    for k in (
                        "key",
                        "name",
                        "kind",
                        "metric",
                        "target",
                        "rows",
                        "features",
                        "classes",
                        "min_class_count",
                        "group",
                        "url",
                        "origin",
                        "split_source",
                        "test_rows_with_train_match",
                        "data_sha256",
                        "input_sha256",
                    )
                }
            )
            t = read(CACHE / "plans" / f"{key}.json")
            check_table(t, meta)
            out.write((json.dumps(t, allow_nan=False, separators=(",", ":")) + "\n").encode())
            with np.load(CACHE / "plans" / f"{key}.npz", allow_pickle=False) as data:
                predictions.update({k: data[k] for k in data.files})
    _write_csv(OUT / "sources.csv", sources, list(sources[0]))
    np.savez_compressed(PREDICTIONS, **predictions)


if __name__ == "__main__":
    if not SEAL.exists():
        seal()
    result = validate()
    lock(SEAL, result)
    print(json.dumps(result, indent=2))
