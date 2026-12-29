"""Offline checks for the independent multibudget validation study."""

import json
import xml.etree.ElementTree as ET
from collections import Counter
from copy import deepcopy
from math import ceil

import numpy as np
import pandas as pd
import pytest

from benchmarks import data, timed, validation, validation_midpoint
from benchmarks.validation_data import _suite, repeated_inputs
from benchmarks.validation_report import budget_changes, check_run, matched_pairs
from benchmarks.validation_view import explorer, overview, winners


def test_new_tasks_do_not_overlap_the_previous_panel():
    validation.check_panel(data._MANIFEST)
    sources = list(validation.SOURCES.values())
    assert Counter(s["metric"] for s in sources) == {"roc_auc": 3, "log_loss": 3, "rmse": 3}
    assert sorted(s["rows"] for s in sources)[-3:] == [44819, 45211, 53940]
    assert all(s["suite_id"] == (269 if s["metric"] == "rmse" else 271) for s in sources)
    assert not set(validation.TASKS) & set(data.TASKS)
    assert len({s["dataset_id"] for s in sources}) == len(sources)
    assert len(validation.TASKS) * len(timed.CASES) * len(validation.LEVELS) * len(timed.METHODS) == 2430


@pytest.mark.parametrize("field", ["name", "task_id", "data_sha256", "dataset_id"])
def test_any_reused_input_is_detected(field):
    prior = deepcopy(data._MANIFEST)
    prior["tasks"][0][field] = next(iter(validation.SOURCES.values()))[field]
    with pytest.raises(ValueError, match=field):
        validation.check_panel(prior)


def test_pilot_calibration_and_levels():
    for item in validation.PANEL["tasks"]:
        t = item["source"]["task_id"]
        raw = item["pilot_seconds"]
        expected = max(0.4, ceil(7 * max(raw[m] for m in timed.METHODS)) / 10)
        assert item["base_seconds"] == expected
        for level in validation.LEVELS:
            budget = validation.budgets(level)[t]
            assert budget["seconds_per_fit"] == pytest.approx(level * expected)
            scaled = budget["pilot_seconds"]
            assert scaled["single"] / 30 == pytest.approx(raw["single"] / 18)
            assert scaled["selection"] / 30 == pytest.approx(raw["selection"] / 18)
            assert scaled["stack"] - scaled["single"] == pytest.approx(raw["stack"] - raw["single"])
    with pytest.raises(ValueError, match="level"):
        validation.budgets(3)


def test_cache_key_separates_levels_and_preserves_old_config():
    previous = timed._config(4)
    unique = set()
    for level in validation.LEVELS:
        config = validation.configuration(4, level)
        assert (config["min_trials"], config["max_trials"]) == (9, 300)
        assert config["seeds"] == [42, 137, 2026]
        assert "benchmarks/validation_panel.json" in config["source_sha256"]
        unique.add(validation._digest(config))
    assert len(unique) == 3
    assert previous == timed._config(4)


def test_supplement_is_midway_between_the_two_shortest_budgets_and_separately_cached():
    original = validation.configuration(4, 1)
    supplement = validation_midpoint.configuration(4)
    assert validation.LEVELS == (1, 2, 4)
    assert supplement["level"] == 1.5
    assert validation._digest(supplement) != validation._digest(original)
    assert "benchmarks/validation_midpoint.py" in supplement["source_sha256"]
    assert original == validation.configuration(4, 1)
    assert sum(b["seconds_per_fit"] for b in supplement["budgets"].values()) * 30 == pytest.approx(481.5)
    for k, b in supplement["budgets"].items():
        assert b["seconds_per_fit"] == pytest.approx(1.5 * original["budgets"][k]["seconds_per_fit"])
        assert b["pilot_seconds"] == original["budgets"][k]["pilot_seconds"]
    with pytest.raises(ValueError, match="Incorrect"):
        check_run({"configuration": supplement}, 2)


def test_each_worker_uses_the_requested_time_account(monkeypatch):
    stamps = []

    def block(t, m, n, cache, out, identity):
        stamps.append((n, timed.BUDGETS[t]["seconds_per_fit"], identity))

    monkeypatch.setattr(timed, "_block", block)
    monkeypatch.setattr(timed, "BUDGETS", {})
    for k in (4, 1, 2):
        validation._job(233211, "vote", k, None, None, str(k))
    assert stamps == [(30, 11.6, "4"), (30, 2.9, "1"), (30, 5.8, "2")]


def test_cross_budget_aggregation_respects_direction():
    levels = {}
    for k in validation.LEVELS:
        levels[k] = {
            "tasks": [
                {"task_id": 1, "metric": "roc_auc", "single": 0.8, "stack": 0.05 * k, "vote": 0.9 - 0.1 * k},
                {"task_id": 2, "metric": "rmse", "single": 1 / k, "stack": 1 / k, "vote": 1.0},
            ]
        }
    changes = budget_changes(levels)
    assert len(changes) == 3
    for counts in changes.values():
        assert counts["single"] == {"wins": 1, "ties": 1, "losses": 0}
        assert counts["stack"] == {"wins": 2, "ties": 0, "losses": 0}
        assert counts["vote"] == {"wins": 0, "ties": 1, "losses": 1}
    levels[4]["tasks"].reverse()
    with pytest.raises(ValueError, match="Unpaired"):
        budget_changes(levels)


def test_wrong_level_and_relabelled_budget_are_rejected():
    cfg = validation.configuration(4, 1)
    with pytest.raises(ValueError, match="Incorrect"):
        check_run({"configuration": cfg}, 2)
    cfg["level"] = 2
    with pytest.raises(ValueError, match="Incorrect"):
        check_run({"configuration": cfg}, 2)


def test_feature_matches_count_once_per_test_row_with_missing_values():
    X = pd.DataFrame({"n": [1, 2, 1, 1, 5], "group": pd.Categorical(["x", None, "x", "x", None])})
    a, b = np.array([0, 1]), np.array([2, 3, 4])
    assert repeated_inputs(X, {0: (a, b), 1: (b, a)}) == 3
    X.loc[4, "n"] = 2
    assert repeated_inputs(X, {0: (a, b), 1: (b, a)}) == 5


def test_read_suite_metadata():
    fixture = json.dumps(
        {"study": {"id": "269", "main_entity_type": "task", "tasks": {"task_id": ["1", "2"]}}}
    )
    assert _suite(fixture, 269) == {1, 2}
    with pytest.raises(ValueError, match="suite"):
        _suite(fixture, 271)


def test_winners_preserve_ties_in_both_metric_directions():
    scores = {"single": 0.6, "stack": 0.6 + 1e-11, "vote": 0.3}
    assert winners({"metric": "roc_auc", **scores}) == ["single", "stack"]
    assert winners({"metric": "log_loss", **scores}) == ["vote"]
    assert winners({"metric": "rmse", **scores}) == ["vote"]


def test_pairwise_timing_filter_does_not_discard_a_matched_pair():
    task = {
        "metric": "roc_auc",
        "single": 0.6,
        "stack": 0.7,
        "vote": 0.9,
        "auto": 0.9,
        "seconds": {"single": 20.0, "stack": 25.0, "vote": 20.5},
    }
    counts = matched_pairs([task])
    assert counts["vote_vs_single"] == {"wins": 1, "ties": 0, "losses": 0}
    for key in ("vote_vs_stack", "stack_vs_single"):
        assert sum(counts[key].values()) == 0


def test_offline_results_show_the_requested_seed_and_all_tasks():
    tasks = []
    for _, metric in validation.TASKS.values():
        scores = {"metric": metric, "single": 0.55, "stack": 0.60, "vote": 0.63}
        seeds = {str(seed): {**scores, "single": 0.88} for seed in timed.SEEDS}
        tasks.append({**scores, "seed_means": seeds, "spread": 0.2 if not tasks else 0.01})
    stats = {level: {"tasks": tasks} for level in validation.LEVELS}
    full = ET.fromstring(overview(stats))
    assert "All three search seeds" in full.findtext("{*}title")
    assert len(full.findall(".//{*}rect")) == 1 + len(tasks) * len(stats)
    assert list(full.itertext()).count("Vote†") == len(stats)
    assert "0.88000" not in list(full.itertext())
    seed = ET.fromstring(overview(stats, 42))
    assert "Search seed 42" in seed.findtext("{*}title")
    assert list(seed.itertext()).count("0.88000") == 9
    html = explorer(stats)
    assert html.count('name="seed"') == html.count("<section") == 4
    assert "<script" not in html and "src=" not in html
    for value in timed.SEEDS:
        assert f"#seed{value}:checked ~ .seed{value}" in html
