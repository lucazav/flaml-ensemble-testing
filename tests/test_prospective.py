"""Guards for independent panel coverage, timing, statistics and candidate reuse."""

from copy import deepcopy
from itertools import product

import pytest

from benchmarks.prospective import CASES, REGIMES, arms
from benchmarks.prospective.fit import allocate, projected
from benchmarks.prospective.stats import groups, summarize

SAMPLE = {
    key: {"name": key, "metric": metric}
    for key, metric in (("a", "roc_auc"), ("b", "log_loss"), ("c", "rmse"))
}


def cases():
    for key, m in SAMPLE.items():
        for regime, (fold, seed), arm in product(REGIMES, CASES, arms(m["metric"])):
            score = 0.6
            if arm == "adaptive":
                score += 0.1 if m["metric"] == "roc_auc" else -0.1
            yield {
                **m,
                "arm": arm,
                "regime": regime,
                "fold": fold,
                "seed": seed,
                "key": key,
                "score": score,
                "members": 1,
                "trials": 15,
                "search": 0.75,
                "post": 0.25,
                "selection": 0.0,
                "repeat": 0.0,
                "seconds": 1.0,
                "warnings": 0,
                "rechecked": 0,
                "screening": 0,
            }


def test_full_grid_and_holm_family():
    result = summarize(list(cases()), SAMPLE)
    primary = [r for r in result["comparisons"] if r["primary"]]
    assert len(primary) == 10
    for r in primary:
        assert r["tasks"] == r["wins"] == (2 if r["comparator"] == "scaled" else 3)
        assert r["holm_family_size"] == 10
        assert r["qualified"] and not r["improvement"]
        assert r["all_seeds_agree_tasks"] == r["tasks"]
    assert len(result["seeds"]) == 3 * len(result["datasets"])


@pytest.mark.parametrize("change", ["duplicate", "missing", "scaled_regression", "wrong_trials", "bad_clock"])
def test_invalid_cases(change):
    rows = list(cases())
    if change == "duplicate":
        rows.append(rows[0])
    elif change == "missing":
        rows.pop()
    elif change == "scaled_regression":
        rows[-1]["arm"] = "scaled"
    elif change == "wrong_trials":
        rows[0]["trials"] = 14
    elif change == "bad_clock":
        rows[0]["seconds"] = 0.3
    with pytest.raises(ValueError):
        groups(rows, SAMPLE)


def test_timing_qualification_requires_all_dataset_totals():
    rows = list(cases())
    for row in rows:
        if row["arm"] == "adaptive" and row["regime"] == "time" and row["key"] == "c":
            row.update(seconds=1.06, search=0.81)
    result = summarize(rows, SAMPLE)
    for r in result["comparisons"]:
        if r["primary"]:
            assert r["qualified"] == (r["regime"] == "trials" or r["comparator"] == "scaled")


def test_projection_and_replay_are_clock_only():
    t = list(range(1, 21))
    probe = {"repeat": 15, "shortlist": list(range(5))}
    assert projected("repeated", t, probe) == [2 * n for n in t]
    assert projected("adaptive", t, probe) == [n + 3 * min(n, 5) for n in t]
    assert projected("fast", t, probe) == t

    def measure(i, arm, n):
        return {"seconds": n, "selection": 0, "post": 0, "trials": n, "irrelevant": 1.0}

    records = [{"times": t, "probes": {}} for _ in CASES]
    selected = allocate("fast", [12] * 6, records, measure)
    assert selected["trials"] == [12] * 6
    saved = deepcopy(records)
    for record in saved:
        record["probes"]["fast"]["12"]["irrelevant"] = -1.0
    assert allocate("fast", [12] * 6, saved, None) == selected
    saved[1]["probes"]["fast"].pop("12")
    with pytest.raises(ValueError, match="Missing elapsed"):
        allocate("fast", [12] * 6, saved, None)


def test_explorer_exposes_only_eligible_methods_and_escapes_titles():
    from benchmarks.prospective.explore import page, payload

    sample = {k: v | {"group": "rdata"} for k, v in SAMPLE.items()}
    sample["a"]["name"] = "Example </script> title"
    rows = [row | {"name": sample[row["key"]]["name"]} for row in cases()]
    data = payload(rows, sample)
    for task in data["datasets"]:
        for fits in task["fits"].values():
            assert ("scaled" in fits) == (task["metric"] != "rmse")
    html = page(data)
    assert "Example </script>" not in html and r"Example \u003c/script>" in html
    assert "Both panels" not in html and "105 previously" not in html and "plannedCount" not in html
    assert "All collections" in html and 'value="classification"' in html


def test_protocol_preserves_the_original_control_and_screening_sources():
    import json
    from pathlib import Path

    from benchmarks.study105.collect import fingerprint

    old = json.loads(Path("results/adaptive/methods.json").read_text())["fingerprints"]
    files = [
        path
        for path in old
        if path.startswith(("benchmarks/study105/", "benchmarks/shortlist/", "benchmarks/adaptive/"))
    ]
    assert "benchmarks/adaptive/select.py" in files
    assert "benchmarks/study105/selection.py" in files
    assert fingerprint(files) == {name: old[name] for name in files}


def test_outer_categories_are_learned_from_training_rows_only():
    import numpy as np
    import pandas as pd
    from flaml.automl.data import DataTransformer
    from flaml.automl.task.factory import task_factory

    from benchmarks.prospective.panel import raw_categories

    frame = pd.DataFrame({"x": pd.Categorical(["a", "c", "a", "c", None, "b"])})
    x = raw_categories(frame).iloc[:5].copy()
    y = np.array([0, 1, 1, 0, 1])
    transformer = DataTransformer()
    transformer.fit_transform(x, y, task_factory("classification", x, y))
    assert "b" not in transformer._ordinal_encoder.categories_[0]
    assert set(frame.x.cat.categories) == {"a", "b", "c"}


def test_rank_direction_can_differ_from_practical_win_direction():
    from benchmarks.prospective.stats import rank_balance

    points = [{"margin_units": v} for v in [1.25] * 7 + [-0.75] * 43 + [0.0]]
    assert rank_balance(points) == 329 - 946
    assert rank_balance([{"margin_units": 0}]) == 0


def test_standalone_auditor_rejects_an_altered_comparison(tmp_path):
    import csv

    from benchmarks.prospective.crosscheck import verify

    path = tmp_path / "comparisons.csv"
    header = ["regime", "arm", "comparator", "scope", "signed_rank_balance"]
    identity = ("time", "adaptive", "stack", "all")
    with path.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerows([header, [*identity, 7]])
    verify({identity: {"signed_rank_balance": 7.0}}, path)
    with pytest.raises(ValueError, match="signed_rank_balance"):
        verify({identity: {"signed_rank_balance": -7.0}}, path)
