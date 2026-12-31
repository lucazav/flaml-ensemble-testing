"""Audit the archived pilot and write paired summaries without fitting any models."""

import csv
import gzip
import json
from collections import Counter
from itertools import product
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median

from ..portfolio_report import _counts, _delta, _wtl
from ..run import _digest
from .pilot import JOBS, LARGE, OUT, SEEDS, SMALL

METHODS = (
    "stack",
    "reference",
    "fast",
    "ensemble",
    "diversity",
    "corrective",
    "bootstrap",
    "cost",
    "conditional",
    "combined",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def audit_parity(manifest):
    with (OUT / "parity.csv").open() as src:
        rows = list(csv.DictReader(src))
    expected = set(product(manifest, (0, 3, 6), (0, 5), SEEDS))
    keys = {(r["key"], int(r["size"]), int(r["fold"]), int(r["seed"])) for r in rows}
    require(keys == expected and len(rows) == len(keys), "Incomplete library replay")
    for r in rows:
        require(r["metric"] == manifest[r["key"]]["metric"], "Unexpected metric")
        require(r["weights_equal"] == r["trajectory_equal"] == "True", "Different path or weights")
        require(
            all(0 <= float(r[f"{part}_difference"]) <= 1e-12 for part in ("test", "validation")),
            "Different scores",
        )
        require(int(r["repeats"]) == 3, "Expected three timing repeats")
    for metric in ("roc_auc", "log_loss", "rmse", "all"):
        matched = [r for r in rows if metric in ("all", r["metric"])]
        before, after = [
            sum(float(r[f"{label}_seconds"]) for r in matched) for label in ("reference", "accelerated")
        ]
        print(metric, len(matched), round(before, 3), round(after, 3), round(before / after, 2))
    print(
        "Maximum score differences",
        *(max(float(r[f"{part}_difference"]) for r in rows) for part in ("test", "validation")),
    )


def dispatch(detail):
    return [[t["learner"], t["dispatched"]] for t in detail["guidance"]]


def audit_block(block, manifest):
    key, seed, validation = block["job"]
    meta = manifest[key]
    expected = set(METHODS)
    if meta["metric"] == "roc_auc":
        expected.remove("corrective")
    details = block["details"]
    rows = {r["method"]: r for r in block["runs"]}
    require(set(rows) == expected == set(details) and len(rows) == len(block["runs"]), "Unpaired methods")
    stack = details["stack"]["dispatch"]
    require(len(stack) == 15 and details["stack"]["stack"]["meta_learner"], "Unverified stack")
    for name, row in rows.items():
        d = details[name]
        require([row["key"], row["seed"], row["validation"]] == [key, seed, validation], "Mislabeled result")
        require(
            row["input"] == meta["input_sha256"] and row["split"] == meta["folds"][0]["sha256"],
            "Unexpected data or fold",
        )
        require(row["metric"] == meta["metric"] and isfinite(row["score"]), "Invalid metric or score")
        require(row["trials"] == 15 and row["starts"] == _digest(stack[:3]), "Unmatched search")
        require(all(row[k] > 0 for k in ("bytes", "members", "seconds", "ms_1", "ms_100")), "Invalid cost")
        if name == "stack":
            continue
        require(isfinite(row["validation_vote"]) and isfinite(row["validation_single"]), "Missing score")
        require(
            isclose(sum(m["weight"] for m in d["members"]), 1.0, abs_tol=1e-12)
            and all(m["weight"] > 0 for m in d["members"]),
            "Invalid weights",
        )
        if name in ("ensemble", "diversity", "combined"):
            trace = dispatch(d)
            require(
                len(trace) == 15 and trace[:9] == stack[:9] and d["search"]["actual_directed_trials"] == 6,
                "Unexpected guided phase",
            )
            require(
                d["new_vs_stack"] == len(set(map(_digest, trace[9:])) - set(map(_digest, stack))),
                "Wrong number of new configurations",
            )
            for t in d["guidance"][9:]:
                require(
                    isclose(t["baseline_loss"] - t["combined_loss"], t["contribution"])
                    and isclose(t["objective"], -t["contribution"] - t["diversity_bonus"])
                    and max(t["contribution"], 0) / 2 >= t["diversity_bonus"] >= 0,
                    "Invalid feedback",
                )
        if name in ("bootstrap", "combined"):
            b = d["bootstrap"]
            require(b["repeats"] == 20 and b["valid_repeats"] > 0, "Missing bootstrap weights")
        if name in ("cost", "combined"):
            policy = d["cost"]
            chosen = policy["chosen"]
            require(
                chosen in policy["frontier"]
                and chosen["feasible"]
                and chosen["within_score_tolerance"]
                and isclose(chosen["score"], row["validation_vote"], abs_tol=1e-12),
                "Inconsistent cost policy",
            )
    require(
        rows["fast"]["score"] == rows["reference"]["score"]
        and all(
            details["fast"][k] == details["reference"][k]
            for k in ("base_path", "members", "predictions_digest")
        ),
        "Different accelerated vote",
    )
    if meta["metric"] != "rmse":
        exit_log = details["fast"]["exit"]
        require(exit_log["label_digest"] == exit_log["full_digest"], "Changed labels")
        require(
            exit_log["n_labels"] * len(details["fast"]["members"]) == exit_log["possible_rows"],
            "Unexpected member count",
        )
        require(
            exit_log["possible_rows"] == exit_log["evaluated_rows"] + exit_log["skipped_rows"],
            "Inconsistent classification work",
        )
    require(block["bias"]["valid_oob_repeats"] > 0, "No out-of-bag diagnostic")


def task_means(runs):
    tasks = []
    for mode, keys, seeds in (("holdout", SMALL + LARGE, SEEDS), ("cv", SMALL, (42,))):
        for key, name in product(keys, METHODS):
            paired = [r for r in runs if (r["key"], r["method"], r["validation"]) == (key, name, mode)]
            if not paired:
                continue
            require(sorted(r["seed"] for r in paired) == list(seeds), "Unexpected seeds")
            row = {k: paired[0][k] for k in ("key", "name", "metric", "validation", "method")}
            row["seeds"] = len(paired)
            for column in ("score", "seconds", "selection_seconds", "members", "bytes", "ms_1", "ms_100"):
                row[column] = mean(r[column] for r in paired)
            tasks.append(row)
    return tasks


def comparisons(tasks):
    results = []
    for mode, name, reference in product(("holdout", "cv"), METHODS, ("reference", "stack", "fast")):
        if name == reference:
            continue
        rows = [r for r in tasks if r["validation"] == mode and r["method"] == name]
        paired = {r["key"]: r for r in tasks if r["validation"] == mode and r["method"] == reference}
        deltas = [_delta(r["metric"], r["score"], paired[r["key"]]["score"]) for r in rows]
        result = {"validation": mode, "method": name, "comparator": reference, "tasks": len(rows)}
        for kind in ("practical", "raw"):
            result[kind] = _wtl(_counts(d[kind + "_sign"] for d in deltas))
        for col in ("seconds", "members", "bytes", "ms_1", "ms_100"):
            result[col + "_ratio"] = sum(r[col] for r in rows) / sum(paired[r["key"]][col] for r in rows)
        results.append(result)
    return results


def describe(blocks):
    details = [block["details"] for block in blocks]
    print("Blocks", len(blocks))
    for name in METHODS:
        rows = [r for block in blocks for r in block["runs"] if r["method"] == name]
        print(
            name,
            *(
                round(f(r[col] for r in rows), 4)
                for f, col in [
                    (sum, "seconds"),
                    (median, "seconds"),
                    (sum, "selection_seconds"),
                    (median, "members"),
                    (median, "bytes"),
                    (median, "ms_1"),
                    (median, "ms_100"),
                ]
            ),
        )
    print(
        "Directed novelty",
        sum(d["ensemble"]["new_vs_stack"] for d in details),
        "changed by diversity",
        sum(
            u != v
            for d in details
            for u, v in zip(dispatch(d["ensemble"]), dispatch(d["diversity"]), strict=True)
        ),
        "bonuses",
        sum(r["diversity_bonus"] > 0 for d in details for r in d["diversity"]["guidance"][9:]),
    )
    print("Gate", Counter(d["conditional"]["conditional"].get("reason", "accepted") for d in details))
    print(
        "Bootstrap valid, out of bag, average coverage",
        *(
            sum(d["bootstrap"]["bootstrap"][k] for d in details)
            for k in ("valid_repeats", "valid_oob_repeats")
        ),
        mean(d["bootstrap"]["bootstrap"]["scored_oob_coverage"] for d in details),
    )
    print(
        "Procedure selection",
        sum(b["bias"]["valid_oob_repeats"] for b in blocks),
        "positive optimism",
        sum(b["bias"]["optimism"] > 0 for b in blocks),
    )
    exits = [d["fast"]["exit"] for d in details if d["fast"]["exit"]]
    print("Skipped / possible", sum(e["skipped_rows"] for e in exits), sum(e["possible_rows"] for e in exits))
    for size in (1, 100):
        print(
            "label ms",
            size,
            *[round(median(e[f"{k}_ms_{size}"] for e in exits), 4) for k in ("full", "early")],
            "faster",
            sum(e[f"early_ms_{size}"] < e[f"full_ms_{size}"] for e in exits),
            "/",
            len(exits),
        )


def main():
    manifest = {}
    for path in ("results/independent/frozen.json", "results/specialists/large.json"):
        manifest.update(json.loads(Path(path).read_text())["manifest"])
    audit_parity(manifest)
    with gzip.open(OUT / "pilot.jsonl.gz") as src:
        blocks = list(map(json.loads, src))
    require([tuple(b["job"]) for b in blocks] == JOBS, "Incomplete pilot")
    require(len({_digest(b["run"]) for b in blocks}) == 1, "Mixed code or settings")
    print(blocks[0]["run"])
    for block in blocks:
        audit_block(block, manifest)
    runs = [r for block in blocks for r in block["runs"]]
    with (OUT / "pilot.csv").open() as src:
        expected = [{k: "" if v is None else str(v) for k, v in row.items()} for row in runs]
        require(
            len(runs) == 203 and list(csv.DictReader(src)) == expected, "Summary differs from raw archive"
        )
    tasks = task_means(runs)
    write_csv("tasks.csv", tasks)
    write_csv("comparisons.csv", comparisons(tasks))
    for mode in ("holdout", "cv"):
        print(mode)
        describe([b for b in blocks if b["job"][2] == mode])


if __name__ == "__main__":
    main()
