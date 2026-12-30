import csv
import gzip
import json
import sys
from types import ModuleType

import pytest

from benchmarks.ablation_report import main, pair_rows, summarize_pairs

SELECTORS = ("azure15", "greedy15", "cap15", "azure40", "greedy40", "cap40")


def _case(
    task=1,
    metric="roc_auc",
    panel="original",
    trials=15,
    fold=0,
    seed=42,
    scores=(0.50, 0.53, 0.54, 0.58),
):
    a0, c0, a3, c3 = scores
    for prefix, azure, cap in ((0, a0, c0), (3, a3, c3), (15, a3, c3)):
        yield {
            "task_id": task,
            "name": f"Task {task}",
            "panel": panel,
            "metric": metric,
            "trials": trials,
            "fold": fold,
            "seed": seed,
            "prefix": prefix,
            "status": "ok",
            "n_trials": trials,
            "n_starts": prefix,
            "n_candidates": 6,
            "invalid_trials": 0,
            "duplicate_trials": trials - 6,
            "inner_digest": "a" * 64,
            "pool_digest": "b" * 64,
            "search_seconds": 2.0,
            "native_refit_seconds": 1.0,
            "wall_fit_seconds": 9.0,
            "single_score": azure,
            "single_id": 0,
            "variants": {
                name: {
                    "score": cap if name.startswith("cap") else azure,
                    "gated_score": azure,
                    "use_vote": False,
                    "members": [[1, 15]],
                    "extra_refit_seconds": 0.5,
                    "selection_seconds": 0.25,
                }
                for name in SELECTORS
            },
        }


def _analyze(rows):
    return summarize_pairs(pair_rows(rows), draws=100)["trials"]["15"]


def test_identical_seed_replays_are_counted_per_complete_task_fold():
    rows = [row for seed in (42, 137, 2026) for fold in (0, 1) for row in _case(seed=seed, fold=fold)]
    rows[0]["pool_digest"] = "e" * 64
    result = _analyze(rows)["all"]["seed_replay"]
    assert result["0"]["complete_folds"] == 2
    assert result["0"]["identical_pools"] == 1
    assert result["15"]["identical_pools"] == 2
    assert result["3"]["identical_holdouts"] == 2
    assert result["3"]["duplicate_trials"] == 6 * 9
    assert _analyze(list(_case()))["all"]["seed_replay"]["15"]["complete_folds"] == 0


def test_factorial_effects_share_a_loss_baseline_and_keep_the_signed_interaction():
    rows = list(_case()) + list(
        _case(task=2, metric="log_loss", panel="later", scores=(0.40, 0.30, 0.20, 0.16))
    )
    result = _analyze(rows)
    stats = result["all"]["contrasts"]

    def changes(effect):
        tasks = sorted(stats[effect]["task_results"], key=lambda task: task["task_id"])
        return [task["change"] for task in tasks]

    assert changes("portfolio_at_azure") == pytest.approx([0.04, 0.50])
    assert changes("portfolio_at_cap") == pytest.approx([0.05, 0.35])
    assert changes("selector_at_cfo") == pytest.approx([0.03, 0.25])
    assert changes("selector_at_short") == pytest.approx([0.04, 0.10])
    assert changes("joint") == pytest.approx([0.08, 0.60])
    assert changes("portfolio_main") == pytest.approx([0.045, 0.425])
    assert changes("selector_main") == pytest.approx([0.035, 0.175])
    assert changes("interaction") == pytest.approx([0.01, -0.15])
    assert stats["interaction"]["by_metric"]["roc_auc"]["mean_change"] == pytest.approx(0.01)
    assert stats["interaction"]["by_metric"]["log_loss"]["mean_change"] == pytest.approx(-0.15)
    assert stats["interaction"]["practical"] == {"wins": 1, "ties": 0, "losses": 1}
    assert stats["interaction"]["bootstrap_95"] == [0, 0]
    assert result["original"]["contrasts"]["interaction"]["bootstrap_95"] == [1, 1]
    assert result["later"]["contrasts"]["interaction"]["bootstrap_95"] == [-1, -1]
    loss = result["later"]["contrasts"]["portfolio_at_cap"]["task_results"][0]
    assert loss["candidate_score"] == 0.16
    assert loss["reference_score"] == 0.30
    assert loss["loss_denominator"] == 0.40
    pair = result["later"]["diagnostics"]["pair_portfolio_at_cap"]["task_results"][0]
    assert pair["change"] == pytest.approx(0.14 / 0.30)
    assert pair["loss_denominator"] == 0.30
    for index in range(2):
        assert changes("portfolio_at_cap")[index] - changes("portfolio_at_azure")[index] == pytest.approx(
            changes("interaction")[index]
        )
        assert changes("portfolio_main")[index] + changes("selector_main")[index] == pytest.approx(
            changes("joint")[index]
        )


def test_equal_fold_weight_and_seed_sensitivity_with_complete_task_pairing():
    rows = [
        *list(_case(scores=(0.5, 0.5, 0.7, 0.7))),
        *list(_case(seed=137, scores=(0.5, 0.5, 0.51, 0.51))),
        *list(_case(fold=1, scores=(0.5, 0.5, 0.43, 0.43))),
        *list(_case(task=2, scores=(0.5, 0.5, 0.499, 0.499))),
        *list(_case(task=3)),
        *list(_case(task=3, seed=137)),
    ]
    rows[-2].update(status="failed", error="ExampleError")
    result = _analyze(rows)["all"]
    contrast = result["contrasts"]["portfolio_main"]
    assert contrast["task_results"][0]["change"] == pytest.approx(0.0175)
    assert contrast["raw"] == {"wins": 1, "ties": 0, "losses": 1}
    assert contrast["practical"] == {"wins": 1, "ties": 1, "losses": 0}
    assert contrast["coverage"] == {"expected_tasks": 3, "tasks": 2, "expected_cases": 6, "cases": 5}
    assert contrast["by_seed"]["42"]["coverage"]["tasks"] == 3
    assert contrast["by_seed"]["137"]["coverage"]["tasks"] == 1
    assert result["contrasts"]["selector_at_cfo"]["coverage"]["tasks"] == 2
    assert result["diagnostics"]["pair_selector_at_cfo"]["coverage"]["tasks"] == 3


def test_zero_loss_is_reported_without_dividing_or_mixing_units():
    rows = list(_case(metric="rmse", scores=(0.0, 0.05, 0.1, 0.25)))
    result = _analyze(rows)["all"]
    interaction = result["contrasts"]["interaction"]
    effect = interaction["task_results"][0]
    assert effect["change"] == pytest.approx(-0.10)
    assert effect["units"] == "absolute_loss"
    assert interaction["by_metric"]["rmse"]["mean_change"] is None
    assert interaction["raw"] == {"wins": 0, "ties": 0, "losses": 1}
    assert interaction["practical"] == {"wins": 0, "ties": 0, "losses": 0}
    assert interaction["bootstrap_95"] is None
    assert result["contrasts"]["selector_at_cfo"]["practical"] == {"wins": 0, "ties": 0, "losses": 0}
    assert result["diagnostics"]["pair_selector_at_cfo"]["practical"] == {"wins": 0, "ties": 0, "losses": 1}


def test_pooled_refits_are_charged_per_arm_and_never_charged_twice():
    rows = list(_case())
    paired = pair_rows(rows)[0]
    assert paired["p0_single_seconds"] == pytest.approx(3.0)
    assert paired["p0_azure15_seconds"] == pytest.approx(3.75)
    assert paired["p0_azure15_gated_seconds"] == pytest.approx(3.25)
    assert paired["p0_wall_fit_seconds"] == pytest.approx(9.0)
    rows[0]["variants"]["azure15"].update(use_vote=True, members=[[0, 15]], extra_refit_seconds=0.0)
    paired = pair_rows(rows)[0]
    assert paired["p0_azure15_seconds"] == pytest.approx(3.25)
    assert paired["p0_azure15_gated_seconds"] == pytest.approx(3.25)
    rows[0]["variants"]["greedy15"]["members"] = [[0, 5], [1, 5], [2, 4], [3, 1]]
    rates = _analyze(rows)["all"]["timing"]["0"]
    assert rates["greedy15_over_three"] == 1
    assert rates["cap15_gate_native"] == 1


def test_cli_audits_gzip_and_publishes_all_report_artifacts(tmp_path, monkeypatch):
    raw = {"configuration": {}, "configuration_id": "test-run", "rows": [*_case(), *_case(trials=30)]}
    source = tmp_path / "source runs.json.gz"
    with gzip.open(source, "wt", encoding="utf-8") as handle:
        json.dump(raw, handle)
    auditor = ModuleType("benchmarks.ablation_audit")
    audited = []
    auditor.audit_run = audited.append
    monkeypatch.setitem(sys.modules, auditor.__name__, auditor)
    output = tmp_path / "report"
    main(["--input", str(source), "--output", str(output)])
    assert audited == [raw]
    assert {path.name for path in output.iterdir()} == {"REPORT.md", "TASKS.md", "summary.json", "paired.csv"}
    summary = json.loads((output / "summary.json").read_text())
    assert summary["source"]["configuration_id"] == "test-run"
    assert set(summary["trials"]) == {"15", "30"}
    with (output / "paired.csv").open(newline="") as handle:
        pairs = list(csv.DictReader(handle))
    assert len(pairs) == 2
    assert pairs[0]["p3_cap15_score"] == "0.58"
    report = (output / "REPORT.md").read_text()
    assert "../source%20runs.json.gz" in report
    assert "Difference in differences" in report
    assert "Search time ratio" in report
    tasks = (output / "TASKS.md").read_text()
    assert "Task 1" in tasks
    assert "0.500000 | 0.540000 | 0.530000 | 0.580000" in tasks
