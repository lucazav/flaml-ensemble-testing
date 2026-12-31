"""Audit the frozen study grid, measured fits, and selected budgets."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from itertools import product
from math import fsum, isclose, isfinite
from pathlib import Path
from re import fullmatch

_CASES = tuple(product((0, 5), (42, 137, 2026)))
_ARMS = (
    "stack",
    "scaled",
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
_STACKS = {"stack", "scaled"}
_GUIDED = {"ensemble", "diversity", "combined"}
_LEARNERS = {"rf", "extra_tree", "lgbm"}
_KINDS = {"roc_auc": "binary", "log_loss": "multiclass", "rmse": "regression"}
# Dispatched cost-three starts in the pinned CFO environment. CFO's rounding
# of continuous starting parameters is reflected in the observed digest.
_STARTS = {
    "roc_auc": "a49528ae66bd17db4a9e1774736e582d24b685c1803879b6c63ad42a09d59e6c",
    "log_loss": "8e829be98987f2497f105e4f2f02b3b69562835544fe8fe536ef2fabc8d36671",
    "rmse": "2be904b8d51478da2f517c4afae0b78e2096a8913a6e0701eda4d1e1e41ad0ed",
}


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def _integer(value, low, high):
    return type(value) is int and low <= value <= high


def _hash(value):
    return type(value) is str and fullmatch(r"[0-9a-f]{64}", value) is not None


def _text(value):
    return type(value) is str and bool(value.strip())


def _score(value, metric):
    return _number(value) and 0 <= value and (metric != "roc_auc" or value <= 1 + 1e-14)


def _close(a, b, *, absolute=1e-12):
    return isclose(a, b, rel_tol=1e-12, abs_tol=absolute)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _case(row):
    return row["key"], row["fold"], row["seed"], row["arm"]


def _fit_id(row):
    return (*_case(row), row["trials"])


def _eligible(arm, metric):
    return (arm != "scaled" or metric != "rmse") and (arm != "corrective" or metric != "roc_auc")


def _ids(values, trials, *, unique=False):
    return (
        type(values) is list
        and bool(values)
        and all(_integer(value, 0, trials - 1) for value in values)
        and (not unique or len(set(values)) == len(values))
    )


def _weights(values, size):
    return (
        type(values) is list
        and len(values) == size
        and all(_number(value) and 0 < value <= 1 + 1e-12 for value in values)
        and _close(fsum(values), 1.0)
    )


def _stack(diagnostics, arm, metric, members):
    stack = diagnostics["stack"]
    expected = "Pipeline" if arm == "scaled" else "RidgeCV" if metric == "rmse" else "LogisticRegression"
    names = stack["learners"]
    _need(type(stack["passthrough"]) is bool, "stack passthrough must identify actual feature use")
    _need(
        type(names) is list and len(names) == members == len(set(names)) and set(names) <= _LEARNERS,
        "invalid stack learners",
    )
    _need(stack["search_metadata_source"] == "pre_stack_winner", "invalid stack search metadata source")
    _need(stack["meta_learner"] == expected, "wrong final stack estimator")
    if arm == "scaled":
        _need(_integer(stack["meta_iterations"], 1, 2000), "invalid scaled stack iteration count")
    else:
        _need("meta_iterations" not in stack, "unexpected scaled stack diagnostics")


def _guidance(diagnostics, trials, arm, metric):
    search, events = diagnostics["search"], diagnostics["guidance"]
    actual = diagnostics["actual_directed_trials"]
    warmup = min(trials, max(trials - round(0.4 * trials), 6))
    counts = {
        "trial_budget": trials,
        "planned_start_capacity": 3,
        "planned_individual_trials": warmup,
        "planned_directed_trials": trials - warmup,
        "actual_individual_trials": trials - actual,
        "actual_directed_trials": actual,
        "actual_portfolio_trials": 3,
    }
    _need(
        all(_integer(search[k], value, value) for k, value in counts.items()),
        "inconsistent guided trial counts",
    )
    _need(actual <= trials - warmup, "guided trials precede the required warm-up")
    _need(
        search["objective"] == ("diversity" if arm == "diversity" else "ensemble"), "wrong guided objective"
    )
    _need(
        (search["reason"] is None if actual else _text(search["reason"])) and type(events) is list,
        "missing guided execution status",
    )
    _need(len(events) == actual, "missing guided feedback")
    epochs = (actual + 5) // 6
    _need(_integer(search["reference_epochs"], epochs, epochs), "inconsistent guided reference count")
    reference_fields = {"baseline_loss", "reference_trial_ids", "reference_weights", "seed_trial_ids"}
    for i, event in enumerate(events):
        index, epoch = trials - actual + i, 1 + i // 6
        _need(
            _integer(event["trial_id"], index, index), "guided trial identity is not a completed trial suffix"
        )
        _need(
            _integer(event["reference_epoch"], epoch, epoch),
            "guided reference did not refresh every six trials",
        )
        _need(
            reference_fields.intersection(event) == (reference_fields if i % 6 == 0 else set()),
            "invalid reference change evidence",
        )
        if i % 6 == 0:
            ref, seeds = event["reference_trial_ids"], event["seed_trial_ids"]
            _need(_ids(ref, index, unique=True), "guided reference uses an unavailable trial")
            _need(_weights(event["reference_weights"], len(ref)), "invalid guided reference weights")
            _need(_score(event["baseline_loss"], metric), "invalid guided reference loss")
            _need(
                type(seeds) is dict
                and seeds.keys() <= _LEARNERS
                and all(_integer(x, 0, index - 1) for x in seeds.values()),
                "invalid guided seed IDs",
            )
        loss, contribution, bonus, objective, correlation = (
            event[k]
            for k in ("standalone_loss", "contribution", "diversity_bonus", "objective", "error_correlation")
        )
        _need(loss is None or _score(loss, metric), "invalid guided standalone loss")
        if objective is None:
            _need(all(x is None for x in (contribution, bonus, correlation)), "incomplete guided feedback")
            continue
        _need(
            loss is not None and all(_number(x) for x in (contribution, bonus, objective)),
            "invalid guided feedback",
        )
        _need(
            correlation is None or (_number(correlation) and -1 <= correlation <= 1),
            "invalid guided correlation",
        )
        expected_bonus = 0.0
        if arm == "diversity" and contribution > 0 and correlation is not None:
            expected_bonus = min(0.5 * contribution, 0.01 * (1 - correlation) / 2)
        _need(
            bonus >= 0 and _close(bonus, expected_bonus) and _close(objective, -contribution - bonus),
            "guided objective inconsistent with contribution or diversity bonus",
        )


def _exit(exit, labels, members):
    total, evaluated, skipped = (exit[k] for k in ("possible_rows", "evaluated_rows", "skipped_rows"))
    _need(_integer(total, labels * members, labels * members), "incorrect early-exit member-row count")
    _need(
        _integer(evaluated, labels, total) and _integer(skipped, 0, total) and evaluated + skipped == total,
        "invalid early-exit work accounting",
    )
    _need(
        _hash(exit["label_digest"]) and exit["label_digest"] == exit["full_digest"],
        "early labels differ from full probabilities",
    )
    reason = exit["reason"]
    _need(reason is None or (_text(reason) and skipped == 0), "early-exit fallback skipped evaluations")


def _bootstrap(bootstrap):
    valid, oob, coverage = (
        bootstrap[k] for k in ("valid_repeats", "valid_oob_repeats", "scored_oob_coverage")
    )
    _need(
        _integer(bootstrap["repeats"], 20, 20) and _integer(valid, 0, 20) and _integer(oob, 0, valid),
        "invalid bootstrap repeat counts",
    )
    _need(
        _number(coverage) and 0 <= coverage <= 1 and (coverage > 0) == (oob > 0),
        "invalid bootstrap out-of-bag coverage",
    )
    _need(
        bootstrap["fallback"] == (None if valid else "no_valid_bootstrap_draws"), "invalid bootstrap fallback"
    )


def _cost(cost, trials, metric, weights, validation):
    chosen = cost["chosen"]
    _need(
        cost["feasible"] is True and chosen["feasible"] is True and chosen["over_caps"] == [],
        "infeasible cost policy choice",
    )
    _need(chosen["within_score_tolerance"] is True, "cost policy choice outside its score tolerance")
    _need(
        _integer(cost["frontier_size"], 1, min(trials, 50) + min(trials, 15) + 1),
        "invalid cost frontier size",
    )
    indices, active = chosen["indices"], chosen["weights"]
    _need(
        _ids(indices, min(trials, 50), unique=True) and len(indices) == len(weights),
        "invalid cost policy candidate indices",
    )
    _need(
        _weights(active, len(indices)) and all(_close(a, b) for a, b in zip(active, weights, strict=True)),
        "cost choice weights differ from the deployed vote",
    )
    _need(
        _score(chosen["score"], metric) and _close(chosen["score"], validation),
        "cost choice score differs from deployed validation score",
    )
    _need(
        all(_number(chosen[k]) and chosen[k] >= 0 for k in ("refit_seconds", "latency_ms")),
        "invalid cost estimate",
    )
    _need(type(chosen["bytes"]) is int and chosen["bytes"] >= 0, "invalid model size estimate")
    origins = chosen["origins"]
    _need(type(origins) is list and bool(origins), "missing origin for cost policy choice")
    for origin in origins:
        kind = origin["kind"]
        _need(
            kind == "final"
            or (kind == "prefix" and _integer(origin["size"], 1, min(trials, 15)))
            or (kind == "singleton" and _integer(origin["candidate"], 0, min(trials, 50) - 1)),
            "invalid origin for cost policy choice",
        )


def _conditional(gate, metric, validation):
    _need(
        gate["validation_metric"] == metric
        and gate["optimized_metric"] == ("mse" if metric == "rmse" else "log_loss"),
        "wrong conditional vote metric",
    )
    _need(
        all(
            gate.get(field) is None or _score(gate[field], metric)
            for field in ("base_score", "cross_fitted_score", "fitted_score")
        ),
        "invalid conditional validation score",
    )
    if gate["applied"] is False:
        _need(_text(gate["reason"]), "missing conditional vote fallback reason")
        return
    _need(
        gate["applied"] is True and _integer(gate["cross_fitted_splits"], 3, 3),
        "invalid conditional gate fit status",
    )
    base, cross, fitted = (gate[key] for key in ("base_score", "cross_fitted_score", "fitted_score"))
    _need(
        all(_score(x, metric) for x in (base, cross, fitted)) and _close(fitted, validation),
        "conditional scores disagree with fitted vote",
    )
    direction = 1 if metric == "roc_auc" else -1
    _need(
        all(direction * (x - base) > max(1e-12, 1e-6 * abs(base)) for x in (cross, fitted)),
        "conditional gate applied without validation gain",
    )
    _need(
        type(gate["signal_count"]) is int and gate["signal_count"] > 0,
        "conditional vote has no fitted feature signals",
    )


def _prefix_matches(path, ids, weights):
    seen = Counter()
    for size, index in enumerate(path, 1):
        seen[index] += 1
        if list(seen) == ids and all(
            _close(count / size, weight) for count, weight in zip(seen.values(), weights, strict=True)
        ):
            return True
    return False


def _vote(diagnostics, arm, metric, trials, members, test_rows):
    selector = diagnostics["selector"]
    fallback = diagnostics.get("selector_fallback_reason")
    if arm == "reference":
        _need(
            selector == "reference" and fallback is None, "original vote did not use the reference selector"
        )
    else:
        _need(
            (selector == "accelerated" and fallback is None) or (selector == "reference" and _text(fallback)),
            "accelerated selector status lacks a fallback reason",
        )
    ids, weights, path = (diagnostics[k] for k in ("trial_ids", "weights", "base_path"))
    _need(
        _ids(ids, trials, unique=True) and members <= len(ids) <= min(trials, 50),
        "invalid vote member trial IDs",
    )
    _need(_weights(weights, len(ids)), "invalid vote weights")
    _need(_ids(path, trials) and len(path) == min(trials, 15), "invalid greedy path")
    validation = diagnostics["validation_vote"]
    _need(
        _score(validation, metric) and _score(diagnostics["validation_single"], metric),
        "invalid validation scores",
    )
    if arm in {"reference", "fast", "ensemble", "diversity", "conditional"}:
        _need(_prefix_matches(path, ids, weights), "weights are inconsistent with the recorded greedy path")
    if arm in _GUIDED:
        _guidance(diagnostics, trials, arm, metric)
    if arm == "fast" and metric != "rmse":
        _exit(diagnostics["exit"], test_rows, len(ids))
    if arm == "corrective" or (arm == "combined" and metric != "roc_auc"):
        correction = diagnostics["corrective"]
        _need(
            correction["applied"] is True
            and _integer(correction["proposals"], 1, min(trials, 15))
            and _score(correction["score"], metric)
            and correction["reason"] is None,
            "invalid corrective optimization evidence",
        )
    if arm in {"bootstrap", "combined"}:
        _bootstrap(diagnostics["bootstrap"])
    if arm in {"cost", "combined"}:
        _cost(diagnostics["cost"], trials, metric, weights, validation)
    if arm == "conditional":
        _conditional(diagnostics["conditional"], metric, validation)


def _raw(row, manifest, version, expected, *, stack_limit=15):
    key, fold, seed, arm, trials = _fit_id(row)
    _need(
        _integer(fold, 0, 5) and _integer(seed, 42, 2026) and (key, fold, seed, arm) in expected,
        "unexpected case or ineligible arm",
    )
    meta = manifest[key]
    metric = meta["metric"]
    _need("regime" not in row and "budget" not in row, "selected metadata in raw fit")
    _need(
        row["version"] == version and row["name"] == meta["name"] and row["metric"] == metric,
        "fit metadata or version disagrees with the manifest",
    )
    _need(
        row["input"] == meta["input_sha256"] and row["split"] == meta["folds"][fold]["sha256"],
        "wrong input or split fingerprint",
    )
    _need(_integer(trials, 3, 96) and (arm != "stack" or trials == stack_limit), "invalid trial count")
    _need(_integer(row["members"], 1, min(trials, 50)), "invalid physical member count")
    _need(
        type(row["warnings"]) is int and row["warnings"] >= 0 and _score(row["score"], metric),
        "invalid warning count or outer score",
    )
    _need(
        _hash(row["predictions"]) and row["starts"] == _STARTS[metric],
        "unknown prediction or portfolio signature",
    )
    _need(
        _hash(row["dispatch"]) if arm in _STACKS | _GUIDED else row["dispatch"] is None,
        "invalid dispatch signature",
    )
    total, search, selection, post = (row[k] for k in ("seconds", "search", "selection", "post"))
    _need(
        all(_number(x) for x in (total, search, selection, post))
        and 0 < search <= total
        and 0 <= selection <= total
        and 0 <= post <= total,
        "invalid fit phase timing",
    )
    _need(
        _close(fsum((search, selection, post)), total)
        and (selection == 0 if arm in _STACKS else selection > 0),
        "fit phase timings do not sum to elapsed time",
    )
    diagnostics = row["diagnostics"]
    _need(
        type(diagnostics) is dict
        and _integer(diagnostics["actual_directed_trials"], 0, trials if arm in _GUIDED else 0),
        "invalid directed trial count",
    )
    required = (
        {"stack"}
        if arm in _STACKS
        else {"selector", "validation_single", "validation_vote", "trial_ids", "weights", "base_path"}
    )
    for feature, enabled in (
        ("exit", arm == "fast" and metric != "rmse"),
        ("search", arm in _GUIDED),
        ("guidance", arm in _GUIDED),
        ("corrective", arm == "corrective" or (arm == "combined" and metric != "roc_auc")),
        ("bootstrap", arm in {"bootstrap", "combined"}),
        ("cost", arm in {"cost", "combined"}),
        ("conditional", arm == "conditional"),
    ):
        if enabled:
            required.add(feature)
    allowed = required | {"actual_directed_trials"}
    if arm not in _STACKS and arm != "reference":
        allowed.add("selector_fallback_reason")
    _need(required <= diagnostics.keys() <= allowed, "missing or unexpected intervention evidence")
    if arm in _STACKS:
        _stack(diagnostics, arm, metric, row["members"])
    else:
        _vote(diagnostics, arm, metric, trials, row["members"], meta["folds"][fold]["test"])


def _ratio(first, second):
    return max(first, second) / min(first, second)


def _pool(arms):
    if not arms:
        return {"seconds": 0.0, "stack_seconds": 0.0, "relative_gap": None, "within_2pct": False}
    seconds = fsum(x["seconds"] for x in arms)
    stack = fsum(x["stack_seconds"] for x in arms)
    ratio = _ratio(seconds, stack)
    _need(isfinite(ratio), "nonfinite pooled time ratio")
    return {
        "seconds": seconds,
        "stack_seconds": stack,
        "relative_gap": ratio - 1,
        "within_2pct": max(seconds, stack) <= 1.02 * min(seconds, stack),
    }


def _coverage(selected, manifest):
    coverage = defaultdict(list)
    for key, meta in sorted(manifest.items()):
        budgets = [selected["time", key, fold, seed, "stack"]["seconds"] for fold, seed in _CASES]
        stack = fsum(budgets)
        for arm in _ARMS:
            if not _eligible(arm, meta["metric"]):
                continue
            fits = [selected["time", key, fold, seed, arm] for fold, seed in _CASES]
            seconds = fsum(r["seconds"] for r in fits)
            ratio = _ratio(seconds, stack)
            case_gaps = [
                _ratio(fit["seconds"], budget) - 1 for fit, budget in zip(fits, budgets, strict=True)
            ]
            _need(isfinite(ratio) and all(isfinite(x) for x in case_gaps), "nonfinite time ratio")
            coverage[arm].append(
                {
                    "key": key,
                    "metric": meta["metric"],
                    "seconds": seconds,
                    "stack_seconds": stack,
                    "relative_gap": ratio - 1,
                    "within_5pct": max(seconds, stack) <= 1.05 * min(seconds, stack),
                    "max_case_gap": max(case_gaps),
                    "within_10pct_cases": sum(
                        max(fit["seconds"], budget) <= 1.10 * min(fit["seconds"], budget)
                        for fit, budget in zip(fits, budgets, strict=True)
                    ),
                    "min_count_cases": sum(fit["trials"] == 3 for fit in fits),
                    "max_count_cases": sum(fit["trials"] == 96 for fit in fits),
                }
            )
    result = {}
    for arm, datasets in coverage.items():
        matched = [row for row in datasets if row["within_5pct"]]
        result[arm] = {
            "eligible_datasets": len(datasets),
            "within_5pct": len(matched),
            "pooled": _pool(datasets),
            "matched_pooled": _pool(matched),
            "misses": [row for row in datasets if not row["within_5pct"]],
            "per_dataset": datasets,
        }
    return result


def _option_counts(rows):
    results = defaultdict(Counter)
    for row in rows:
        arm, diagnostics = row["arm"], row["diagnostics"]
        counts = results[arm]
        counts["fits"] += 1
        if arm in _STACKS:
            counts["passthrough_fits"] += int(diagnostics["stack"]["passthrough"])
        elif arm != "reference":
            counts["selector_fallbacks"] += int(diagnostics["selector"] == "reference")
        if arm in _GUIDED:
            actual = diagnostics["actual_directed_trials"]
            counts["directed_trials"] += actual
            counts["fits_without_guidance"] += int(actual == 0)
        if "exit" in diagnostics:
            counts["exit_possible_rows"] += diagnostics["exit"]["possible_rows"]
            counts["exit_skipped_rows"] += diagnostics["exit"]["skipped_rows"]
        if "bootstrap" in diagnostics:
            counts["bootstrap_valid_repeats"] += diagnostics["bootstrap"]["valid_repeats"]
            counts["bootstrap_valid_oob_repeats"] += diagnostics["bootstrap"]["valid_oob_repeats"]
        if "conditional" in diagnostics:
            counts["fitted_gates"] += int(diagnostics["conditional"]["applied"])
    return {arm: dict(counts) for arm, counts in sorted(results.items())}


def audit(rows, probes, manifest, version):
    """Verify raw measurements and the two selected regimes against the manifest."""
    _need(_hash(version) and type(manifest) is dict and bool(manifest), "invalid study version or manifest")
    for key, meta in manifest.items():
        try:
            _need(key == meta["key"] and _text(key) and _text(meta["name"]), "invalid dataset identity")
            _need(
                meta["kind"] == _KINDS[meta["metric"]] and _hash(meta["input_sha256"]),
                "invalid dataset metric or identity",
            )
            for fold in (0, 5):
                desc = meta["folds"][fold]
                _need(
                    _hash(desc["sha256"]) and type(desc["test"]) is int and desc["test"] > 0,
                    "invalid outer fold metadata",
                )
        except (KeyError, TypeError, IndexError, ValueError) as error:
            raise ValueError(f"Manifest {key}: {error}") from error
    expected = {
        (key, fold, seed, arm)
        for key, meta in manifest.items()
        for fold, seed in _CASES
        for arm in _ARMS
        if _eligible(arm, meta["metric"])
    }
    raw, raw_signatures = {}, {}
    for row in probes:
        identity = None
        try:
            identity = _fit_id(row)
            _raw(row, manifest, version, expected)
            _need(identity not in raw, "duplicate raw fit")
            raw[identity], raw_signatures[identity] = row, _canonical(row)
        except (KeyError, TypeError, IndexError, OverflowError, ValueError) as error:
            raise ValueError(f"Raw fit {identity}: {error}") from error
    _need(all((*case, 15) in raw for case in expected), "raw fixed-trial coverage is incomplete")

    selected, selected_ids = {}, set()
    for row in rows:
        identity = None
        try:
            regime = row["regime"]
            case = _case(row)
            identity = _fit_id(row)
            _need(regime in {"trials", "time"} and case in expected, "unexpected selected regime or case")
            _need(
                (regime != "trials" and row["arm"] != "stack") or row["trials"] == 15,
                "fixed trials and the timed stack must use 15 trials",
            )
            _need((regime, *case) not in selected, "duplicate selected case")
            budget = raw[(*case[:3], "stack", 15)]["seconds"]
            _need(
                _number(row["budget"]) and row["budget"] == budget,
                "budget differs from its fixed 15-trial stack fit",
            )
            payload = {key: value for key, value in row.items() if key not in {"regime", "budget"}}
            _need(
                identity in raw and _canonical(payload) == raw_signatures[identity],
                "selected fit differs from its raw measurement",
            )
            selected[(regime, *case)] = row
            selected_ids.add(identity)
        except (KeyError, TypeError, IndexError, OverflowError, ValueError) as error:
            raise ValueError(f"Selected fit {identity}: {error}") from error
    _need(len(selected) == 2 * len(expected), "selected fit coverage is incomplete")

    scaled_pairs, stack_differences, parity_pairs = 0, [], 0
    for key, meta in sorted(manifest.items()):
        for fold, seed in _CASES:
            case = (key, fold, seed)
            fixed = {arm: raw[(*case, arm, 15)] for arm in ("stack", "reference", "fast")}
            ref, fast = fixed["reference"], fixed["fast"]
            same = ("trial_ids", "weights", "base_path", "validation_single", "validation_vote")
            _need(
                all(ref[k] == fast[k] for k in ("score", "predictions", "members"))
                and all(ref["diagnostics"][k] == fast["diagnostics"][k] for k in same),
                f"Fixed reference and fast parity failed for {case}",
            )
            parity_pairs += 1
            if meta["metric"] == "rmse":
                continue
            stack, scaled = fixed["stack"], raw[(*case, "scaled", 15)]
            _need(stack["dispatch"] == scaled["dispatch"], f"Fixed stack dispatch mismatch for {case}")
            scaled_pairs += 1
            a, b = stack["diagnostics"]["stack"], scaled["diagnostics"]["stack"]
            if any(a[field] != b[field] for field in ("learners", "passthrough")):
                stack_differences.append(
                    {
                        "key": key,
                        "fold": fold,
                        "seed": seed,
                        **{
                            name: {f: value[f] for f in ("learners", "passthrough")}
                            for name, value in (("stack", a), ("scaled", b))
                        },
                    }
                )

    unused = [r for key, r in raw.items() if key not in selected_ids]
    return {
        "version": version,
        "datasets": len(manifest),
        "cases": len(_CASES) * len(manifest),
        "fixed_fits": len(expected),
        "matched_time_fits": len(expected),
        "selected_rows": len(selected),
        "selected_unique_fits": len(selected_ids),
        "raw_fits": len(raw),
        "raw_seconds": fsum(r["seconds"] for r in raw.values()),
        "unselected_fits": len(unused),
        "unselected_seconds": fsum(r["seconds"] for r in unused),
        "selector_parity_pairs": parity_pairs,
        "fixed_stack_pairs": scaled_pairs,
        "fixed_stack_feature_or_learner_differences": stack_differences,
        "time_coverage": _coverage(selected, manifest),
        "option_evidence": {
            regime: _option_counts(row for row in selected.values() if row["regime"] == regime)
            for regime in ("trials", "time")
        },
        "evidence_limits": [
            "Cost feasibility and tolerance flags are recorded by the fitter. The raw fits do not include the full feasible frontier or the training target scale needed to recompute the tolerance.",
            "Prediction, dispatch, and portfolio digests are recorded by the fitter. The raw fits do not include the arrays or full trial configurations needed to reconstruct them.",
        ],
    }


def _read(path):
    if path.is_dir():
        return [json.loads(source.read_text()) for source in sorted(path.glob("*/*.json"))]
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as source:
            text = source.read()
        extension = path.with_suffix("").suffix
    else:
        text, extension = path.read_text(), path.suffix
    return (
        [json.loads(line) for line in text.splitlines() if line.strip()]
        if extension == ".jsonl"
        else json.loads(text)
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", "--selected", type=Path, required=True)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    manifest = {}
    for path in args.manifest:
        data = _read(path)
        panel = data.get("manifest", data)
        _need(not manifest.keys() & panel.keys(), "duplicate dataset in manifests")
        manifest.update(panel)
    report = json.dumps(
        audit(_read(args.rows), _read(args.probes), manifest, args.version),
        indent=2,
        allow_nan=False,
        sort_keys=True,
    )
    if args.output is None:
        print(report)
    else:
        args.output.write_text(report + "\n")


if __name__ == "__main__":
    main()
