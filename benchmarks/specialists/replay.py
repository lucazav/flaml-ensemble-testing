"""Measure selection on training predictions and match completed fits by time alone."""

import argparse
import gzip
import json
import multiprocessing as mp
import os
import pickle
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from ..portfolio_run import _score_predictions
from ..run import THREAD_ENV, _digest
from .collect import CASES, OUT, ROOT, STARTS, cache_file
from .selection import fit

KINDS = {"rmse": "regression", "roc_auc": "binary", "log_loss": "multiclass"}


def measure(lib, n, metric, recipe):
    start = perf_counter()
    combo = fit(lib, n, metric, recipe)
    ids = {lib["ids"][i] for i in combo.members}
    seconds = perf_counter() - start
    if not np.allclose(combo.weights.sum(axis=1), 1.0) or np.any(combo.weights < 0):
        raise ValueError("Invalid weights")
    search = lib["times"][n - 1]
    refits = sum(lib["refit"][name] for name in sorted(ids))
    return {
        "trials": n,
        "search": search,
        "selection": seconds,
        "refits": refits,
        "seconds": search + refits + seconds,
        "members": len(ids),
        "combo": combo,
    }


def closest(options, target):
    return min(options, key=lambda n: (abs(options[n]["seconds"] - target), -n))


def cost_curve(lib, metric, recipe, target):
    """Probe measured prefix costs near a stack's allowance without access to outer outcomes."""
    options = {15: measure(lib, 15, metric, recipe)}
    times = np.asarray(lib["times"])
    for _ in range(4):
        n = closest(options, target)
        current = options[n]
        if abs(current["seconds"] - target) < 0.015 * target:
            break
        need = target - current["refits"] - current["selection"]
        candidates = [i for i in range(6, len(times) + 1) if i not in options]
        if not candidates:
            break
        candidate = min(candidates, key=lambda i: abs(times[i - 1] - need))
        if (n == 6 and current["seconds"] > target) or (n == len(times) and current["seconds"] < target):
            break
        options[candidate] = measure(lib, candidate, metric, recipe)
    return options


def match(curves, budgets):
    """Correct aggregate timing debt while favoring a close match on each individual split."""
    total = sum(budgets)
    chosen = [closest(curve, t) for curve, t in zip(curves, budgets, strict=True)]

    def objective(prefixes):
        diffs = [(c[n]["seconds"] - t) for c, n, t in zip(curves, prefixes, budgets, strict=True)]
        return abs(sum(diffs)) / total + 0.08 * sum(abs(d) for d in diffs) / total

    for _ in range(12):
        current = objective(chosen)
        best = chosen
        for i, curve in enumerate(curves):
            for n in curve:
                proposal = chosen.copy()
                proposal[i] = n
                value = objective(proposal)
                if value < current:
                    current, best = value, proposal
        if best == chosen:
            break
        chosen = best
    return chosen


def evaluate(case, metric, method, measured=None):
    """Access the outer targets only when the fitting choices are final."""
    classes = None if metric == "rmse" else np.arange(case["holdout"]["validation"].shape[-1])
    if measured is None:
        obj = case["stack"]
        output = obj["pred"]
        result = {
            "trials": 15,
            "search": obj["search"],
            "refits": obj["seconds"] - obj["search"],
            "seconds": obj["seconds"],
            "selection": 0.0,
            "members": len(obj["meta"]["learners"]),
            "ms": 1000 * obj["latency"],
            "partition": None,
            "routed": False,
            "alpha": [],
        }
    else:
        lib = case["cv" if "C" in method else "holdout"]
        combo = measured["combo"]
        arrays = {i: lib["test_pred"][lib["ids"][i]] for i in combo.members}
        output = combo.predict(arrays, lib["test_x"])
        latency = lib["transform"] + sum(
            lib["latency"][ident] for ident in sorted({lib["ids"][i] for i in arrays})
        )
        warm = {i: p[:1] for i, p in arrays.items()}
        x = lib["test_x"].iloc[:1]
        overhead = []
        for _ in range(3):
            start = perf_counter()
            combo.predict(warm, x)
            overhead.append(perf_counter() - start)
        result = {k: v for k, v in measured.items() if k != "combo"}
        split = combo.split or combo.static_partition
        result.update(
            partition=None if split is None else [str(split[0]), *split[1:]],
            ms=1000 * (latency + median(overhead)),
            routed=combo.split is not None,
            alpha=list(combo.alpha),
        )
    result["score"] = _score_predictions(output, case["test_y"], metric, classes)
    return result


def training_library(lib):
    return {k: lib[k] for k in ("x", "y", "blocks", "validation", "losses", "times", "ids", "refit")}


def compare_block(cases, arm, recipe):
    metric = cases[0]["metric"]
    mode = "cv" if "C" in recipe else "holdout"
    budgets = [case["stack"]["seconds"] for case in cases]
    if arm != "A":
        curves, debt = [], 0.0
        for i, (case, budget) in enumerate(zip(cases, budgets, strict=True)):
            lib = case[mode]
            target = np.clip(budget - debt / (len(cases) - i), 0.65 * budget, 1.35 * budget)
            available = training_library(lib)
            curve = cost_curve(available, metric, recipe, target)
            debt += curve[closest(curve, target)]["seconds"] - budget
            curves.append(curve)
        prefixes = match(curves, budgets)
        # When trial costs jump, closer local choices can leave the block short.
        # Probe one more prefix per case to improve block-level balance.
        for _ in range(2):
            spent = [curve[n]["seconds"] for curve, n in zip(curves, prefixes, strict=True)]
            residual = sum(budgets) - sum(spent)
            if abs(residual) < 0.015 * sum(budgets):
                break
            for i, (curve, n) in enumerate(zip(curves, prefixes, strict=True)):
                lib = cases[i][mode]
                extra = [
                    j for j in range(6, len(lib["times"]) + 1) if j not in curve and (j - n) * residual > 0
                ]
                if not extra:
                    continue
                need = curve[n]["search"] + residual
                candidate = min(extra, key=lambda j: abs(lib["times"][j - 1] - need))
                curve[candidate] = measure(training_library(lib), candidate, metric, recipe)
            prefixes = match(curves, budgets)
    else:
        prefixes = [15] * len(cases)
    rows = []
    for i, case in enumerate(cases):
        record = {
            k: case[k] for k in ("key", "size", "seed", "fold", "metric", "name", "input_digest", "split")
        }
        record.update(arm=arm, recipe=recipe, budget=budgets[i])
        if arm == "A":
            record.update(stack=case["stack"]["meta"])
        selected = {}
        for regime, n in [("trials", 15), ("time", prefixes[i])]:
            if n not in selected:
                selected[n] = evaluate(case, metric, recipe, None if arm == "A" else curves[i][n])
            trace = case["stack" if arm == "A" else mode]["trace"]
            rows.append(
                record
                | selected[n]
                | {
                    "regime": regime,
                    "digest": _digest(trace[:n]),
                    "prefix": _digest([v[:2] for v in trace[: case["size"]]]),
                }
            )
    return rows


def block_name(key, size, stage):
    return ROOT / "replays" / f"{key}-{size}-{stage}.json"


def replay(job):
    key, size, stage, plan = job
    dest = block_name(key, size, stage)
    if dest.exists():
        return key
    cases = []
    for fold, seed in CASES:
        with cache_file((key, size, fold, seed)).open("rb") as handle:
            case = pickle.load(handle)
        if (case["key"], case["size"], case["fold"], case["seed"]) != (key, size, fold, seed):
            raise ValueError("Wrong checkpoint")
        cases.append(case)
    metric = cases[0]["metric"]
    if stage == "base":
        rows = []
        for arm in "ABCDEG" if metric == "rmse" else "ABCDEFG":
            rows.extend(compare_block(cases, arm, arm))
    else:
        recipe = plan[KINDS[metric]]
        if len(recipe) == 1:
            originals = json.loads(block_name(key, size, "base").read_text())
            rows = [r | {"arm": "H"} for r in originals if r["arm"] == recipe]
        else:
            rows = compare_block(cases, "H", recipe)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, allow_nan=False))
    tmp.replace(dest)
    return key


def keys(phase):
    source = OUT / "large.json" if phase == "large" else Path("results/independent/frozen.json")
    return sorted(json.loads(source.read_text())["manifest"])


def archive(phase, stage):
    items = []
    for key in keys(phase):
        for size in STARTS:
            items.extend(json.loads(block_name(key, size, stage).read_text()))
    body = "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in items)
    (OUT / f"{phase}-{stage}.jsonl.gz").write_bytes(gzip.compress(body.encode(), mtime=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["dev", "large"])
    parser.add_argument("stage", choices=["base", "combined"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    assert all(os.getenv(k) == "1" for k in THREAD_ENV)
    (ROOT / "replays").mkdir(parents=True, exist_ok=True)
    plan = json.loads((OUT / "recipe.json").read_text())["recipe"] if args.stage == "combined" else None
    jobs = [(key, size, args.stage, plan) for key in keys(args.phase) for size in STARTS]
    t0 = perf_counter()
    with mp.get_context("fork").Pool(args.workers) as pool:
        for i, key in enumerate(pool.imap_unordered(replay, jobs), 1):
            if i % 6 == 0 or i == len(jobs):
                print(i, len(jobs), key, round(perf_counter() - t0, 1), flush=True)
    archive(args.phase, args.stage)


if __name__ == "__main__":
    main()
