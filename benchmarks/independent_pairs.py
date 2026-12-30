"""Cross-check raw observations and export descriptive head-to-head comparisons."""

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from itertools import permutations
from pathlib import Path
from statistics import fmean, median

from .portfolio_report import _counts, _delta, _wtl


def describe(pairs, level):
    def counts(group):
        return _wtl(
            _counts(_delta(r["metric"], r["candidate"], r["reference"])["practical_sign"] for r in group)
        )

    timed = level.startswith("t")
    qualified = [
        r
        for r in pairs
        if not timed or max(r["seconds"], r["baseline_s"]) / min(r["seconds"], r["baseline_s"]) - 1 <= 0.05
    ]
    gain = None
    ratio = None
    if qualified:
        ratio = sum(r["seconds"] for r in qualified) / sum(r["baseline_s"] for r in qualified)
        metrics = {r["metric"] for r in qualified}
        if len(metrics) == 1:
            if "roc_auc" in metrics:
                gain = median(r["candidate"] - r["reference"] for r in qualified)
            elif all(r["reference"] for r in qualified):
                gain = median((r["reference"] - r["candidate"]) / r["reference"] for r in qualified)
    return {
        "complete_tasks": len(pairs),
        "full": counts(pairs),
        "qualified_tasks": len(qualified),
        "qualified": counts(qualified),
        "qualified_seconds_ratio": ratio,
        "qualified_median_gain": gain,
        "pooled_time_within_2pct": (max(ratio, 1 / ratio) <= 1.02) if timed and ratio else None,
    }


def read_scores(directory, level, manifest, expected):
    by_task = defaultdict(list)
    with gzip.open(directory / f"{level}.jsonl.gz", "rt") as source:
        for line in source:
            r = json.loads(line)
            if r["status"] == "ok":
                if level.startswith("n") and r["trials"] != int(level[1:]):
                    raise ValueError("Unexpected trial count")
                by_task[r["key"], r["arm"]].append((r["score"], r["seconds"]))
    scores = {}
    for key, meta in manifest.items():
        for arm in "ABCDEFGHI":
            mapped = ("F" if meta["metric"] == "rmse" else "E") if arm == "H" else arm
            pairs = by_task[key, mapped]
            ref = expected[level, key, arm]
            if len(pairs) != int(ref["ok"]) or (len(pairs) == 30) != bool(ref["score"]):
                raise ValueError(f"Incorrect coverage at {key}/{level}/{arm}")
            if len(pairs) != 30:
                continue
            score = fmean(x for x, _ in pairs)
            seconds = sum(s for _, s in pairs)
            if not math.isclose(score, float(ref["score"]), rel_tol=1e-12, abs_tol=1e-14) or not math.isclose(
                seconds, float(ref["seconds"]), rel_tol=1e-12
            ):
                raise ValueError(f"Inconsistent task at {key}/{level}/{arm}")
            scores[key, arm] = (score, seconds)
    return scores


def rows(directory):
    manifest = json.loads((directory / "frozen.json").read_bytes())["manifest"]
    summary = json.loads((directory / "summary.json").read_bytes())
    with (directory / "tasks.csv").open(newline="", encoding="utf-8") as file:
        expected = {(r["level"], r["key"], r["arm"]): r for r in csv.DictReader(file)}
    scopes = {"all": list(manifest)}
    for metric in ("roc_auc", "log_loss", "rmse"):
        scopes[metric] = [k for k, m in manifest.items() if m["metric"] == metric]
    scopes["classification"] = scopes["roc_auc"] + scopes["log_loss"]
    scopes["regression"] = scopes["rmse"]
    scopes["rows_ge_2000"] = [k for k, m in manifest.items() if m["rows"] >= 2000]
    scopes["overlap_lt_half"] = [
        k for k, m in manifest.items() if m["test_rows_with_train_match"] * 2 < m["rows"]
    ]
    scopes["published_folds"] = [k for k, m in manifest.items() if m["split_source"] == "official"]
    for level, entry in summary.items():
        scores = read_scores(directory, level, manifest, expected)
        checks = {
            (r["left"], r["right"], r["scope"]): r
            for r in entry["primary"] + entry["other"] + entry["metrics"]
        }
        for a, b in permutations("ABCDEFGHI", 2):
            for scope, keys in scopes.items():
                pairs = [
                    {
                        "metric": manifest[k]["metric"],
                        "candidate": scores[k, a][0],
                        "reference": scores[k, b][0],
                        "seconds": scores[k, a][1],
                        "baseline_s": scores[k, b][1],
                    }
                    for k in keys
                    if (k, a) in scores and (k, b) in scores
                ]
                row = describe(pairs, level)
                ref = checks.get((a, b, scope))
                if ref and (ref["wtl"], ref["matched_wtl"]) != (row["full"], row["qualified"]):
                    raise ValueError(f"Unexpected comparison at {level}/{a}/{b}/{scope}")
                if scope != "regression":
                    yield {
                        "level": level,
                        "candidate": a,
                        "reference": b,
                        "scope": scope,
                        "planned": len(keys),
                    } | row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/independent"))
    directory = parser.parse_args().input
    table = list(rows(directory))
    with (directory / "pairs.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main()
