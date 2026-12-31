"""Pack or reconstruct the complete duration-only allocation and its evidence."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

from ..run import _digest
from . import collect
from .collect import ARMS, CASES, OUT, arms, manifest
from .schedule import Clock, gap, match
from .stats import write_reports
from .subgroups import subgroups


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def lines(path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return list(map(json.loads, file))


def write_lines(path, rows):
    content = "".join(
        json.dumps(r, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n" for r in rows
    )
    path.write_bytes(gzip.compress(content.encode(), mtime=0))


def raw_id(r):
    return r["key"], r["arm"], r["fold"], r["seed"], r["trials"]


def pack(out):
    storage = collect.configure()
    info = manifest()
    probes = []
    plans = []
    for key in sorted(info):
        files = sorted((storage / key).glob("*.json"))
        if not files:
            raise ValueError(f"No data for {key}")
        for p in files:
            row = json.loads(p.read_bytes())
            if p.stem.startswith("plan-"):
                plans.append(row)
            else:
                probes.append(row)
    probes.sort(key=raw_id)
    version = json.loads((storage / "version.json").read_bytes())
    # Validate that all probes have a use in the documented time schedule.
    reconstruct(probes, plans, info)
    out.mkdir(exist_ok=True, parents=True)
    (out / "environment.json").write_text(json.dumps(version, indent=2, sort_keys=True) + "\n")
    write_lines(out / "probes.jsonl.gz", probes)
    write_lines(out / "schedule.jsonl.gz", plans)


def reconstruct(probes, plans, info):
    """Verify every choice again without access to scores, then join the outcomes."""
    index = {raw_id(r): r for r in probes}
    slots = {(p["key"], p["arm"]): p for p in plans}
    if len(index) != len(probes) or len(slots) != len(plans):
        raise ValueError("Duplicate raw observations or schedules")
    pending = set(index)
    expected = {(k, a) for k, m in info.items() for a in arms(m["metric"]) if a != "stack"}
    if set(slots) != expected:
        raise ValueError(f"Incorrect plan coverage {set(slots) ^ expected}")
    rows = []
    for key, meta in sorted(info.items()):
        budgets = [index[key, "stack", f, s, 15]["seconds"] for f, s in CASES]
        for arm in arms(meta["metric"]):

            def get(i, n, k=key, a=arm):
                id_ = (k, a, *CASES[i], n)
                pending.discard(id_)
                return Clock.from_row(index[id_])

            initial = [get(i, 15) for i in range(len(CASES))]
            counts, extras = match(arm, budgets, initial, get)
            if arm != "stack":
                plan = slots[key, arm]
                actual = [
                    index[(key, arm, *case, n)]["seconds"] for case, n in zip(CASES, counts, strict=True)
                ]
                if (
                    list(counts) != plan["trials"]
                    or extras != plan["probes"]
                    or budgets != plan["budgets"]
                    or actual != plan["seconds"]
                    or gap(sum(actual), sum(budgets)) != plan["spread"]
                ):
                    raise ValueError(f"Time allocation does not reproduce for {key}, {arm}")
            for i, case in enumerate(CASES):
                for regime, n in (("trials", 15), ("time", counts[i])):
                    rows.append(index[(key, arm, *case, n)] | {"regime": regime, "budget": budgets[i]})
    if pending:
        raise ValueError(f"Extra probes: {sorted(pending)[:5]}")
    return rows


def task_table(info):
    return [
        {
            "key": k,
            "name": m["name"],
            "metric": m["metric"],
            "target": m["target"],
            "rows": m["rows"],
            "features": m["features"],
            "url": m["url"],
            "input": m["input_sha256"],
            "fold_0": m["folds"][0]["sha256"],
            "fold_5": m["folds"][5]["sha256"],
        }
        for k, m in sorted(info.items())
    ]


def summaries(rows):
    for regime in ("trials", "time"):
        for arm in ARMS:
            runs = [r for r in rows if r["arm"] == arm and r["regime"] == regime]
            by_key = defaultdict(list)
            for r in runs:
                by_key[r["key"]].append(r)
            ratios = [r["seconds"] / r["budget"] for r in runs]
            limits = [r["trials"] for r in runs]
            spend = sum(r["seconds"] for r in runs)
            budget = sum(r["budget"] for r in runs)
            gaps = [gap(sum(r["seconds"] for r in g), sum(r["budget"] for r in g)) for g in by_key.values()]
            yield {
                "regime": regime,
                "arm": arm,
                "datasets": len(by_key),
                "fits": len(runs),
                "seconds": spend,
                "budget": budget,
                "ratio": spend / budget,
                "search": sum(r["search"] for r in runs),
                "selection": sum(r["selection"] for r in runs),
                "post": sum(r["post"] for r in runs),
                "trials_mean": mean(limits),
                "trials_median": median(limits),
                "trials_min": min(limits),
                "trials_max": max(limits),
                "members_median": median(r["members"] for r in runs),
                "trials_3": limits.count(3),
                "trials_96": limits.count(96),
                "guided_fits": sum(r["diagnostics"]["actual_directed_trials"] > 0 for r in runs),
                "warning_fits": sum(r["warnings"] > 0 for r in runs),
                "matched_5pct": sum(v <= 0.05 for v in gaps),
                "worst_dataset_gap": max(gaps),
                "case_ratio_p05": np.quantile(ratios, 0.05),
                "case_ratio_p95": np.quantile(ratios, 0.95),
                "case_ratio_min": min(ratios),
                "case_ratio_max": max(ratios),
                "case_abs_deviation_median": median(abs(v - 1) for v in ratios),
            }


def stage_counts(rows):
    result = {}
    for regime in ("trials", "time"):
        grouped = defaultdict(list)
        for r in rows:
            if r["regime"] == regime:
                grouped[r["arm"]].append(r)
        x = [r["diagnostics"]["exit"] for r in grouped["fast"] if "exit" in r["diagnostics"]]
        guided = [r["diagnostics"]["guidance"] for r in grouped["diversity"]]
        gate = [r["diagnostics"]["conditional"] for r in grouped["conditional"]]
        res = {
            "eligible_labels": len(x),
            "skipped": sum(d["skipped_rows"] for d in x),
            "possible": sum(d["possible_rows"] for d in x),
            "gates": dict(Counter("accepted" if g["applied"] else g["reason"] for g in gate)),
            "diversity_trials": sum(map(len, guided)),
            "diversity_bonus_trials": sum(t["diversity_bonus"] > 0 for g in guided for t in g),
        }
        if regime == "trials":
            res["diversity_changed_dispatch"] = sum(
                a["dispatch"] != b["dispatch"]
                for a, b in zip(grouped["ensemble"], grouped["diversity"], strict=True)
            )
            res["diversity_changed_predictions"] = sum(
                a["predictions"] != b["predictions"]
                for a, b in zip(grouped["ensemble"], grouped["diversity"], strict=True)
            )
        for arm in ("combined", "bootstrap"):
            draws = [r["diagnostics"]["bootstrap"] for r in grouped[arm]]
            res[arm + "_valid"] = sum(d["valid_repeats"] for d in draws)
            res[arm + "_oob"] = sum(d["valid_oob_repeats"] for d in draws)
        for arm in ("combined", "cost"):
            res[arm + "_singletons"] = sum(r["members"] == 1 for r in grouped[arm])
            res[arm + "_kept_final"] = sum(
                any(origin["kind"] == "final" for origin in r["diagnostics"]["cost"]["chosen"]["origins"])
                for r in grouped[arm]
            )
        for a in ("stack", "scaled"):
            res[a + "_convergence"] = dict(Counter(r["metric"] for r in grouped[a] if r["warnings"]))
        result[regime] = res
    return result


def summarize(out):
    from .audit import audit

    info = manifest()
    probes = lines(out / "probes.jsonl.gz")
    plans = lines(out / "schedule.jsonl.gz")
    version = _digest(json.loads((out / "environment.json").read_bytes()))
    rows = reconstruct(probes, plans, info)
    checked = audit(rows, probes, info, version)
    selected = {raw_id(r) for r in rows}
    checked["evidence"] = {
        "distinct_selected_fits": len(selected),
        "measured_fits": len(probes),
        "time_calibration_only_fits": len(probes) - len(selected),
        "fit_seconds": sum(r["seconds"] for r in probes),
        "time_calibration_only_seconds": sum(r["seconds"] for r in probes if raw_id(r) not in selected),
        "replayed_plans": len(plans),
    }
    for name, obj in (("audit", checked), ("stages", stage_counts(rows))):
        (out / f"{name}.json").write_text(json.dumps(obj, sort_keys=True, allow_nan=False, indent=2) + "\n")
    write_csv(out / "sources.csv", task_table(info))
    write_csv(out / "resources.csv", list(summaries(rows)))
    fields = [
        "regime",
        "arm",
        "key",
        "fold",
        "seed",
        "metric",
        "name",
        "trials",
        "score",
        "seconds",
        "budget",
        "search",
        "selection",
        "post",
        "members",
        "warnings",
        "starts",
        "predictions",
    ]
    write_csv(out / "runs.csv", [{k: r[k] for k in fields} for r in rows])
    write_reports(rows, out)
    extra = json.loads(Path("results/specialists/large.json").read_text())["manifest"]
    write_csv(out / "subgroups.csv", list(subgroups(out, extra)))
    print(checked["evidence"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pack", action="store_true", help="Rebuild the raw archive from the local training checkpoints."
    )
    parser.add_argument("--out", type=Path, default=OUT)
    options = parser.parse_args()
    if options.pack:
        pack(options.out)
    summarize(options.out)


if __name__ == "__main__":
    main()
