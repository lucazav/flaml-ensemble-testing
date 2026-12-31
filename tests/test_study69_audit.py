import json
from copy import deepcopy

import pytest

from benchmarks.study69.audit import _ARMS, _CASES, _STARTS, _eligible, audit, main

_VERSION = "a" * 64


def _dataset(key, metric, kind):
    return {
        "key": key,
        "name": f"Test {key}",
        "metric": metric,
        "kind": kind,
        "input_sha256": "a" * 64,
        "folds": [{"test": 48, "sha256": f"{i:064x}"} for i in range(10)],
    }


def _guided(trials, arm):
    warm = min(trials, max(6, trials - round(0.4 * trials)))
    count = trials - warm
    info = {
        "objective": "diversity" if arm == "diversity" else "ensemble",
        "planned_start_capacity": 3,
        "planned_individual_trials": warm,
        "planned_directed_trials": count,
        "actual_individual_trials": warm,
        "actual_directed_trials": count,
        "actual_portfolio_trials": 3,
        "reference_epochs": (count + 5) // 6,
        "trial_budget": trials,
        "reason": None if count else "trial_budget_leaves_no_guided_capacity",
    }
    bonus = 0.0035 if arm == "diversity" else 0.0
    events = []
    for i, index in enumerate(range(warm, trials)):
        event = {
            "trial_id": index,
            "reference_epoch": 1 + i // 6,
            "objective": -0.01 - bonus,
            "standalone_loss": 0.3,
            "contribution": 0.01,
            "error_correlation": 0.3,
            "diversity_bonus": bonus,
        }
        if i % 6 == 0:
            event.update(
                reference_trial_ids=[0], reference_weights=[1.0], baseline_loss=0.25, seed_trial_ids={"rf": 0}
            )
        events.append(event)
    return {"search": info, "guidance": events, "actual_directed_trials": count}


def _row(meta, fold, seed, arm, n=15, seconds=1.0):
    metric = meta["metric"]
    stack = arm in {"stack", "scaled"}
    selection = 0.0 if stack else 0.25
    row = {
        "key": meta["key"],
        "name": meta["name"],
        "metric": metric,
        "arm": arm,
        "fold": fold,
        "seed": seed,
        "input": meta["input_sha256"],
        "split": meta["folds"][fold]["sha256"],
        "version": _VERSION,
        "trials": n,
        "members": 1,
        "score": 0.25,
        "seconds": seconds,
        "search": 0.25,
        "selection": selection,
        "post": seconds - 0.25 - selection,
        "warnings": 0,
        "starts": _STARTS[metric],
        "dispatch": None,
        "predictions": "1" * 64,
    }
    diagnostics = {"actual_directed_trials": 0}
    if stack:
        row["dispatch"] = "2" * 64
        diagnostics["stack"] = {
            "learners": ["rf"],
            "passthrough": True,
            "meta_learner": "Pipeline"
            if arm == "scaled"
            else "RidgeCV"
            if metric == "rmse"
            else "LogisticRegression",
            "search_metadata_source": "pre_stack_winner",
        }
        if arm == "scaled":
            diagnostics["stack"]["meta_iterations"] = 19
    else:
        diagnostics.update(
            selector="reference" if arm == "reference" else "accelerated",
            trial_ids=[0],
            weights=[1.0],
            base_path=[0] * min(15, n),
            validation_single=0.24,
            validation_vote=0.25,
        )
        if arm in {"ensemble", "diversity", "combined"}:
            row["dispatch"] = "3" * 64
            diagnostics.update(_guided(n, arm))
        if arm == "fast" and metric != "rmse":
            diagnostics["exit"] = {
                "possible_rows": 48,
                "evaluated_rows": 48,
                "skipped_rows": 0,
                "label_digest": "4" * 64,
                "full_digest": "4" * 64,
                "reason": "no_early_exit_opportunity",
            }
        if arm == "corrective" or (arm == "combined" and metric != "roc_auc"):
            diagnostics["corrective"] = {
                "applied": True,
                "score": 0.25,
                "proposals": min(15, n),
                "reason": None,
            }
        if arm in {"bootstrap", "combined"}:
            diagnostics["bootstrap"] = {
                "repeats": 20,
                "valid_repeats": 20,
                "valid_oob_repeats": 19,
                "scored_oob_coverage": 0.9,
                "fallback": None,
            }
        if arm in {"cost", "combined"}:
            diagnostics["cost"] = {
                "feasible": True,
                "frontier_size": 2,
                "chosen": {
                    "feasible": True,
                    "over_caps": [],
                    "within_score_tolerance": True,
                    "indices": [0],
                    "weights": [1.0],
                    "score": 0.25,
                    "bytes": 120,
                    "refit_seconds": 0.05,
                    "latency_ms": 0.02,
                    "origins": [{"kind": "final"}],
                },
            }
        if arm == "conditional":
            diagnostics["conditional"] = {
                "validation_metric": metric,
                "optimized_metric": "mse" if metric == "rmse" else "log_loss",
                "applied": False,
                "reason": "a conditional vote needs at least two active members",
            }
    return row | {"diagnostics": diagnostics}


@pytest.fixture
def evidence():
    manifest = {
        key: _dataset(key, metric, kind)
        for key, metric, kind in (
            ("b01", "roc_auc", "binary"),
            ("m01", "log_loss", "multiclass"),
            ("r01", "rmse", "regression"),
        )
    }
    probes = [
        _row(meta, fold, seed, arm)
        for meta in manifest.values()
        for fold, seed in _CASES
        for arm in _ARMS
        if _eligible(arm, meta["metric"])
    ]
    rows = [
        deepcopy(fit) | {"regime": regime, "budget": 1.0} for fit in probes for regime in ("trials", "time")
    ]
    return rows, probes, manifest


def test_audit_reports_timing_misses_and_probe_overhead(evidence):
    rows, probes, manifest = evidence
    raw = _row(manifest["b01"], 0, 42, "combined", n=3, seconds=1.4)
    probes.append(raw)
    unused = _row(manifest["r01"], 0, 42, "fast", n=35)
    probes.append(unused)
    i = next(
        i
        for i, row in enumerate(rows)
        if row["regime"] == "time"
        and (row["key"], row["fold"], row["seed"], row["arm"]) == ("b01", 0, 42, "combined")
    )
    rows[i] = deepcopy(raw) | {"regime": "time", "budget": 1.0}
    report = audit(rows, probes, manifest, _VERSION)
    assert report["datasets"] == 3
    assert report["cases"] == report["selector_parity_pairs"] == 18
    assert report["fixed_stack_pairs"] == 12
    assert report["unselected_fits"] == 1
    assert report["unselected_seconds"] == unused["seconds"]
    assert report["time_coverage"]["scaled"]["eligible_datasets"] == 2
    combined = report["time_coverage"]["combined"]
    assert combined["within_5pct"] == 2
    assert [row["key"] for row in combined["misses"]] == ["b01"]
    assert not combined["pooled"]["within_2pct"]
    assert combined["matched_pooled"]["within_2pct"]
    assert report["option_evidence"]["time"]["combined"]["fits_without_guidance"] == 1
    json.dumps(report, allow_nan=False)


def test_audit_flags_actual_stack_feature_difference(evidence):
    rows, probes, manifest = evidence
    changes = [
        r for r in rows + probes if (r["key"], r["fold"], r["seed"], r["arm"]) == ("b01", 0, 42, "scaled")
    ]
    for row in changes:
        row["diagnostics"]["stack"].update(learners=["extra_tree"], passthrough=False)
    differences = audit(rows, probes, manifest, _VERSION)["fixed_stack_feature_or_learner_differences"]
    assert differences == [
        {
            "key": "b01",
            "fold": 0,
            "seed": 42,
            "stack": {"learners": ["rf"], "passthrough": True},
            "scaled": {"learners": ["extra_tree"], "passthrough": False},
        }
    ]


@pytest.mark.parametrize(
    ("arm", "field", "replacement", "error"),
    [
        ("stack", ("seconds",), float("inf"), "phase timing"),
        ("stack", ("post",), 0.5, "timings do not sum"),
        ("stack", ("split",), "9" * 64, "split fingerprint"),
        ("stack", ("input",), "9" * 64, "input or split"),
        ("stack", ("version",), "9" * 64, "metadata or version"),
        ("fast", ("starts",), "9" * 64, "portfolio signature"),
        ("fast", ("diagnostics", "weights"), [0.8], "vote weights"),
        ("fast", ("diagnostics", "exit", "full_digest"), "9" * 64, "early labels differ"),
        ("fast", ("diagnostics", "exit", "skipped_rows"), 4, "work accounting"),
        ("combined", ("diagnostics", "bootstrap", "valid_oob_repeats"), 21, "repeat counts"),
        ("combined", ("diagnostics", "cost", "chosen", "over_caps"), ["bytes"], "infeasible cost"),
        ("combined", ("diagnostics", "guidance", 0, "objective"), 0.99, "guided objective inconsistent"),
        ("combined", ("diagnostics", "guidance", 0, "reference_trial_ids"), [99], "unavailable trial"),
    ],
)
def test_audit_rejects_bad_raw_evidence(evidence, arm, field, replacement, error):
    rows, probes, manifest = evidence
    item = next(r for r in probes if r["arm"] == arm and r["metric"] == "roc_auc")
    for part in field[:-1]:
        item = item[part]
    item[field[-1]] = replacement
    with pytest.raises(ValueError, match=error):
        audit(rows, probes, manifest, _VERSION)


@pytest.mark.parametrize(
    ("arm", "field", "error"),
    [
        ("scaled", "dispatch", "stack dispatch mismatch"),
        ("fast", "predictions", "reference and fast parity failed"),
    ],
)
def test_audit_rejects_fixed_pair_disagreements_even_when_backed_by_raw_evidence(evidence, arm, field, error):
    rows, probes, manifest = evidence
    for row in rows + probes:
        if (row["key"], row["fold"], row["seed"], row["arm"]) == ("b01", 0, 42, arm):
            row[field] = "9" * 64
    with pytest.raises(ValueError, match=error):
        audit(rows, probes, manifest, _VERSION)


def test_audit_rejects_selection_without_exact_raw_identity(evidence):
    rows, probes, manifest = evidence
    with pytest.raises(ValueError, match="selected fit coverage"):
        audit(rows[:-1], probes, manifest, _VERSION)
    with pytest.raises(ValueError, match="duplicate selected"):
        audit([*rows, rows[0]], probes, manifest, _VERSION)
    with pytest.raises(ValueError, match="duplicate raw"):
        audit(rows, [*probes, probes[0]], manifest, _VERSION)
    with pytest.raises(ValueError, match="raw fixed-trial coverage"):
        audit(rows, probes[:-1], manifest, _VERSION)
    with pytest.raises(ValueError, match="budget differs"):
        audit([rows[0] | {"budget": 2}, *rows[1:]], probes, manifest, _VERSION)
    with pytest.raises(ValueError, match="differs from its raw measurement"):
        audit([rows[0] | {"score": 0.8}, *rows[1:]], probes, manifest, _VERSION)
    with pytest.raises(ValueError, match="ineligible arm"):
        audit(rows, [*probes, _row(manifest["r01"], 0, 42, "scaled")], manifest, _VERSION)


def test_standalone_audit_reads_evidence_files(evidence, tmp_path):
    rows, probes, manifest = evidence
    names = ("rows", "probes", "manifest")
    paths = {name: tmp_path / f"{name}.json" for name in names}
    for name, value in zip(names, (rows, probes, {"manifest": manifest}), strict=True):
        paths[name].write_text(json.dumps(value))
    report = tmp_path / "audit.json"
    args = [word for name in names for word in (f"--{name}", str(paths[name]))]
    main([*args, "--version", _VERSION, "--output", str(report)])
    assert json.loads(report.read_text())["selected_rows"] == len(rows)
