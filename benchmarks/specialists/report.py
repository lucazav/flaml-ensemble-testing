"""Audit each paired comparison, freeze the development rule and summarize both panels."""

import argparse
import gzip
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from ..independent_report import compare, holm
from ..portfolio_report import _counts, _delta, _wtl
from .collect import CASES, OUT, STARTS
from .replay import KINDS

DEV = Path("results/independent/frozen.json")
DECISION = OUT / "recipe.json"
SEEDS = sorted({s for _, s in CASES})
ID = ["key", "size", "fold", "seed"]
DATA = ["regime", "size", "key", "name", "metric", "arm"]


def manifest(phase):
    return json.loads((DEV if phase == "dev" else OUT / "large.json").read_text())["manifest"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(phase, combined=True):
    """Check all records against the predeclared grid and input fingerprints."""
    files = [OUT / f"{phase}-base.jsonl.gz"]
    if combined:
        files.append(OUT / f"{phase}-combined.jsonl.gz")
        recipe = json.loads(DECISION.read_text())["recipe"]
    rows = []
    for path in files:
        with gzip.open(path) as src:
            rows.extend(map(json.loads, src))
    info = manifest(phase)
    expected = {
        (key, size, fold, seed, regime, arm)
        for key, item in info.items()
        for size in STARTS
        for fold, seed in CASES
        for regime in ("trials", "time")
        for arm in ("ABCDEG" if item["metric"] == "rmse" else "ABCDEFG") + ("H" if combined else "")
    }
    for r in rows:
        index = tuple(r[k] for k in [*ID, "regime", "arm"])
        if index not in expected:
            raise ValueError(f"Unexpected or duplicate entry {index}")
        expected.remove(index)
        meta = info[r["key"]]
        if (r["name"], r["metric"], r["input_digest"], r["split"]) != (
            meta["name"],
            meta["metric"],
            meta["input_sha256"],
            meta["folds"][r["fold"]]["sha256"],
        ):
            raise ValueError(f"Unmatched data {index}")
        if r["recipe"] != (recipe[meta["kind"]] if r["arm"] == "H" else r["arm"]):
            raise ValueError(f"Recipe mismatch {index}")
        if (r["regime"] == "trials" or r["arm"] == "A") and r["trials"] != 15:
            raise ValueError(f"Incorrect fixed trial count {index}")
        if r["arm"] == "A" and (r["seconds"] != r["budget"] or not r["stack"]["learners"]):
            raise ValueError(f"Invalid reference {index}")
    if expected:
        raise ValueError(f"Missing {len(expected)} observations")
    raw = pd.DataFrame(rows)
    if not np.isfinite(raw[["seconds", "search", "refits", "selection", "score", "ms"]]).all().all():
        raise ValueError("Nonfinite observation")
    if not raw.trials.between(6, 72).all() or not (raw[["members", "seconds", "ms"]] > 0).all().all():
        raise ValueError("Invalid resource count")
    if not np.allclose(raw.search + raw.selection + raw.refits, raw.seconds):
        raise ValueError("Incorrect cost accounting")
    if raw.groupby(ID)[["prefix", "budget"]].nunique().ne(1).any().any():
        raise ValueError("Mismatched initializations or time allowances")
    return raw


def aggregate(raw):
    """Give each task one score per arm, start and regime. Keep every seed separately."""
    obs = raw.assign(partitioned=raw.partition.notna(), active=raw.alpha.map(lambda a: any(v > 0 for v in a)))
    grouped = obs.groupby(DATA)
    table = grouped.agg(
        score=("score", "mean"),
        seconds=("seconds", "sum"),
        trials=("trials", "median"),
        members=("members", "median"),
        ms=("ms", "median"),
        partitioned=("partitioned", "sum"),
        active=("active", "sum"),
        budget=("budget", "sum"),
    )
    for seed in SEEDS:
        table[f"seed_{seed}"] = obs[obs.seed == seed].groupby(DATA).score.mean()
    table["sensitivity"] = table.score
    return table.reset_index()


def decide(evidence):
    """Choose one recipe from three practical net counts per component."""
    keep = {arm for arm, net in evidence.items() if sum(v > 0 for v in net) >= 2 and sum(net) > 0}
    if {"D", "E"} <= keep:
        keep.remove("E" if sum(evidence["D"]) >= sum(evidence["E"]) else "D")
    return "".join(c for c in "CFGDE" if c in keep) or "B"


def choose(tasks):
    fixed = tasks[tasks.regime == "trials"]
    decision, detail = {}, {}
    for metric, kind in KINDS.items():
        subset = fixed[fixed.metric == metric]
        net, detail[kind] = {}, {}
        for arm in "CDEG" if metric == "rmse" else "CDEFG":
            net[arm], detail[kind][arm] = [], {}
            for size in STARTS:
                paired = subset[subset["size"] == size].pivot(index="key", columns="arm", values="score")
                counts = _counts(
                    _delta(metric, a, b)["practical_sign"] for a, b in zip(paired[arm], paired.B, strict=True)
                )
                net[arm].append(counts["wins"] - counts["losses"])
                detail[kind][arm][str(size)] = _wtl(counts)
        decision[kind] = decide(net)
    return {"recipe": decision, "wins_ties_losses_against_B": detail}


def freeze():
    evidence = choose(aggregate(read("dev", combined=False)))
    sources = [DEV, OUT / "dev-base.jsonl.gz", OUT / "large.json"]
    base = Path("benchmarks/specialists")
    sources.extend(
        base / f
        for f in (
            "PROTOCOL.md",
            "collect.py",
            "external.py",
            "regions.py",
            "selection.py",
            "replay.py",
            "sources.json",
        )
    )
    evidence["sha256"] = {str(f): digest(f) for f in sources}
    if DECISION.exists() and json.loads(DECISION.read_text()) != evidence:
        raise ValueError("Frozen experiment changed. Use a separate research checkout for a new run.")
    DECISION.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    print("Frozen recipes", evidence["recipe"])


def audit_controls(raw):
    """Compare the fixed trial controls with the independent 15-trial archive."""
    aliases = {("A", 0): "B", ("B", 0): "C", ("B", 3): "E", ("B", 6): "F"}
    with gzip.open(DEV.parent / "n15.jsonl.gz") as src:
        scores = {
            (r["key"], r["seed"], r["fold"], r["arm"]): r["score"]
            for r in map(json.loads, src)
            if r["arm"] in "BCEF"
        }
    controls = []
    for r in raw[raw.regime == "trials"].itertuples():
        alias = aliases.get((r.arm, r.size))
        if alias:
            old = scores[r.key, r.seed, r.fold, alias]
            controls.append(
                {
                    "key": r.key,
                    "fold": r.fold,
                    "seed": r.seed,
                    "size": r.size,
                    "arm": r.arm,
                    "archive": old,
                    "current": r.score,
                    "abs_difference": abs(old - r.score),
                    "practical": _delta(r.metric, r.score, old)["practical_sign"],
                }
            )
    diffs = pd.DataFrame(controls)
    diffs.loc[diffs.abs_difference > 1e-9].to_csv(OUT / "control_differences.csv", index=False)
    return {
        "checks": len(controls),
        "different_at_1e-9": int((diffs.abs_difference > 1e-9).sum()),
        "practical_differences": int(diffs.practical.ne(0).sum()),
        "max_absolute": float(diffs.abs_difference.max()),
    }


def contrasts(phase, tasks):
    rows = []
    overlap = {k for k, m in manifest(phase).items() if m["test_rows_with_train_match"] / m["rows"] < 0.5}
    for (regime, size), frame in tasks.groupby(["regime", "size"]):
        for reference, candidates in [("A", "BCDEFGH"), ("B", "CDEFGH")]:
            for candidate in candidates:
                data = frame[frame.metric != "rmse"] if candidate == "F" else frame
                primary = phase == "large" and regime == "time" and candidate == "H" and reference == "A"
                scopes = {"all": data}
                scopes.update({m: f for m, f in data.groupby("metric")})
                if phase == "large":
                    scopes["low_overlap"] = data[data.key.isin(overlap)]
                for scope, sub in scopes.items():
                    test = primary and scope == "all"
                    row = compare(sub, candidate, reference, timed=regime == "time", infer=test)
                    a, b = (sub[sub.arm == name].set_index("key") for name in (candidate, reference))
                    row.update(
                        phase=phase,
                        regime=regime,
                        size=int(size),
                        scope=scope,
                        primary=test,
                        time_ratio=float(a.seconds.sum() / b.seconds.sum()),
                        worst_spread=float(
                            np.maximum(a.seconds / b.seconds, b.seconds / a.seconds).max() - 1
                        ),
                    )
                    if scope in KINDS:
                        change = (
                            (a.score - b.score)
                            if scope == "roc_auc"
                            else (b.score - a.score) / b.score.replace(0, np.nan)
                        )
                        row["median_gain"] = float(change.median()) if change.notna().any() else None
                    rows.append(row)
    primary = [r for r in rows if r["primary"]]
    if primary:
        for r, adj in zip(primary, holm([r["p"] for r in primary]), strict=True):
            r.update(holm=adj, superior=r["matched"] and r["ci"][0] > 0 and adj < 0.05)
    return rows


def summarize(phase):
    plan = json.loads(DECISION.read_text())
    for name, value in plan["sha256"].items():
        if digest(Path(name)) != value:
            raise ValueError(f"Locked input changed {name}")
    raw = read(phase)
    tasks = aggregate(raw)
    if phase == "dev" and choose(tasks)["recipe"] != plan["recipe"]:
        raise ValueError("Recipe does not reproduce")
    fixed = raw[(raw.regime == "trials") & raw.arm.isin(["A", "B"])]
    trace = fixed.pivot(index=ID, columns="arm", values="digest")
    mismatch = trace.A != trace.B
    audit = {
        "observations": len(raw),
        "paired_cases": len(trace),
        "different_15_trial_traces": int(mismatch.sum()),
        "different_cases": [list(i) for i in trace.index[mismatch]],
        "versions": {
            k: version(k) for k in ("flaml", "numpy", "pandas", "lightgbm", "scikit-learn", "scipy")
        },
        "python": platform.python_version(),
    }
    if phase == "dev":
        audit["controls"] = audit_controls(raw)
    tasks.drop(columns="sensitivity").to_csv(OUT / f"{phase}-datasets.csv", index=False)
    costs = (
        raw.assign(ratio=raw.seconds / raw.budget)
        .groupby(["regime", "size", "arm"])
        .agg(
            runs=("key", "size"),
            mean_seconds=("seconds", "mean"),
            seconds=("seconds", "sum"),
            mean_search=("search", "mean"),
            mean_selection=("selection", "mean"),
            mean_refits=("refits", "mean"),
            mean_trials=("trials", "mean"),
            min_trials=("trials", "min"),
            max_trials=("trials", "max"),
            median_members=("members", "median"),
            median_ms=("ms", "median"),
            within_5pct=("ratio", lambda x: int(x.between(1 / 1.05, 1.05).sum())),
            worst_over=("ratio", "max"),
            worst_under=("ratio", "min"),
        )
    )
    costs.to_csv(OUT / f"{phase}-cost.csv")
    rows = contrasts(phase, tasks)
    (OUT / f"{phase}-summary.json").write_text(
        json.dumps({"audit": audit, "comparisons": rows}, indent=2, allow_nan=False) + "\n"
    )
    print(phase, audit)
    for r in rows:
        if r["scope"] == "all" and r["left"] == "H":
            print(
                r["regime"],
                r["size"],
                r["right"],
                r["wtl"],
                r["matched_tasks"],
                round(r["time_ratio"], 4),
                r.get("holm"),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "dev", "large"])
    arg = parser.parse_args().stage
    if arg == "freeze":
        freeze()
    else:
        summarize(arg)
