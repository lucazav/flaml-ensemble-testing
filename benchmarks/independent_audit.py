"""Recheck trial counts, inputs, assignment and timing before analysis."""

import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import pandas as pd

from . import advisor, timed
from . import independent_fit as fit
from .independent_data import unique
from .run import _digest


def _check(condition, detail):
    if not condition:
        raise ValueError(f"Independent validation audit failed: {detail}")


def _json(path):
    return json.loads(path.read_bytes())


def inputs(directory, *, full=True):
    cfg = _json(directory / "frozen.json")
    plans = _json(directory / "calibration.json")
    with gzip.open(directory / "choices.json.gz", "rt") as file:
        choices = json.load(file)
    lock = _json(directory / "lock.json")
    _check(
        lock == {"configuration": _digest(cfg), "calibration": _digest(plans), "choices": _digest(choices)},
        "training lock",
    )
    manifest = cfg["manifest"]
    _check(manifest.keys() == plans.keys() == choices.keys(), "task keys")
    if full:
        root = Path(__file__).resolve().parents[1]
        for name, digest in cfg["sources"].items():
            _check(hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name)
        unique(list(manifest.values()))
        for kind in ("binary", "multiclass", "regression"):
            _check(sum(m["kind"] == kind for m in manifest.values()) == 20, kind)
    for key, info in manifest.items():
        p = plans[key]
        _check(p["base"] == max(0.2, math.ceil(7 * max(p["observed"].values())) / 10), key)
        _check(len(choices[key]) == 10, key)
        for choice in choices[key]:
            if choice["status"] == "failed":
                _check("error" in choice, key)
                continue
            runs = pd.DataFrame(choice["runs"])
            methods = ["single", "cfo", "three"] + {
                "multiclass": ["stack"],
                "regression": ["six"],
                "binary": [],
            }[info["kind"]]
            expected = {(m, f, s) for m in methods for f, s in timed.CASES[:9]}
            _check(
                len(runs) == len(expected) and set(zip(runs.method, runs.fold, runs.seed)) == expected, key
            )
            _check(runs.trials.eq(8).all() and choice["trials"] == 8 * len(runs), key)
            _check(runs.fit_s.sum() <= choice["seconds"], key)
            chosen, _ = advisor._recommend(runs, info["metric"], None, None)
            _check(chosen == choice["choice"], key)
    return manifest, plans, choices, _digest(lock)


def check_observation(row, choice):
    arm, level = row["arm"], row["level"]
    status = row["status"]
    _check(status in ("ok", "infeasible", "failed") and row["seconds"] > 0, "fit status")
    if status == "failed":
        _check(bool(row["error"]) and "score" not in row, "failure")
        return
    if arm in "IJ":
        uses = 36 if arm == "I" else 1
        _check(row["procedure"] == fit.BY_NAME[choice["choice"]], "advisor assignment")
        _check(
            row["pilot_trials"] * uses == choice["trials"]
            and math.isclose(row["pilot_seconds"] * uses, choice["seconds"]),
            "advisor charge",
        )
    else:
        _check(
            row["procedure"] == arm and row["pilot_trials"] == row["pilot_seconds"] == 0, "base assignment"
        )
    if status == "infeasible":
        _check(row["pilot_seconds"] == row["seconds"] >= row["nominal"] and "score" not in row, "infeasible")
        return
    _check(row["model_trials"] + row["pilot_trials"] == row["trials"], "charged trials")
    _check(6 <= row["model_trials"] <= 300 and (level[0] == "t" or row["trials"] == int(level[1:])), "trials")
    _check(math.isclose(row["model_seconds"] + row["pilot_seconds"], row["seconds"]), "fit debit")
    _check(
        math.isclose(row["search_seconds"] + row["post_seconds"], row["model_seconds"], abs_tol=1e-8),
        "phases",
    )
    _check(
        math.isfinite(row["score"])
        and all(row[m] > 0 for m in ("ms_1", "ms_100", "ms_1000", "members", "peak_rss", "model_bytes")),
        "resources",
    )
    proc = row["procedure"]
    _check(row["starts"] == {"D": 3, "E": 3, "F": 6, "G": 3}.get(proc, 0), "prefix")
    if proc == "B":
        _check(bool(row["stack"]["meta_learner"]), "stack")
    if proc == "G":
        _check(row["members"] <= 3, "hybrid cap")
    if proc in "CDEF":
        _check(row["auto"] in ("vote", "single"), "gate")
        ref = row["score"] if row["auto"] == "vote" else row["single_score"]
        _check(row["auto_score"] == ref, "gated score")
    if proc in "CDEFG":
        weights = row["weights"]
        total = sum(w[2] for w in weights)
        _check(
            1 <= total <= 15 and all(w[2] > 0 and math.isclose(w[2] / total, w[3]) for w in weights),
            "weights",
        )


def read_level(directory, level, context):
    manifest, plans, choices, identity = context
    archive = directory / f"{level}.jsonl.gz"
    token = _json(directory / f"{level}.sha256.json")
    _check(token == {"sha256": hashlib.sha256(archive.read_bytes()).hexdigest(), "identity": identity}, level)
    by_block = defaultdict(list)
    priors = {}
    with gzip.open(archive, "rt") as file:
        for line in file:
            row = json.loads(line)
            key, fold, arm = row["key"], row["fold"], row["arm"]
            group = by_block[key, arm]
            _check(row["level"] == level and (fold, row["seed"]) == timed.CASES[len(group)], "pair")
            meta = manifest[key]
            _check(row["split"] == meta["folds"][fold]["sha256"], "partition")
            if level[0] == "t":
                nominal = plans[key]["base"] * int(level[1:])
                _check(row["nominal"] == nominal and row["target"] == timed.allowance(nominal, group), "time")
            _check(priors.setdefault((key, fold), row["prior_score"]) == row["prior_score"], "prior")
            check_observation(row, choices[key][fold])
            row.update(name=meta["name"], metric=meta["metric"])
            group.append(row)
    _check(set(by_block) == {(k, a) for k in manifest for a in fit.arms(level)}, "grid")
    _check(all(len(g) == 30 for g in by_block.values()), "case count")
    return pd.DataFrame(r for group in by_block.values() for r in group)
