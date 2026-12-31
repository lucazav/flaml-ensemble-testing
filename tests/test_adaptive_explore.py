"""Check the standalone explorer using synthetic adaptive-study runs."""

import csv
import json
import re

from benchmarks.adaptive import ARMS, CASES, NEW, explore
from benchmarks.study105.stats import RUN_FIELDS


def _runs_csv(path):
    name = "Synthetic dataset </script><script>"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RUN_FIELDS)
        writer.writeheader()
        for regime, arm, cases, trials in (
            ("trials", "adaptive", CASES, 15),
            ("trials", "fast", CASES, 15),
            ("trials", "same_size", CASES[:-1], 15),
            ("time", "no_cost", CASES, 9),
            ("time", "uniform", CASES, 12),
            ("time", "fixed5", CASES, 13),
        ):
            for fold, seed in cases:
                writer.writerow(
                    {
                        "regime": regime,
                        "panel": "confirm",
                        "key": "sample",
                        "name": name,
                        "metric": "log_loss",
                        "arm": arm,
                        "fold": fold,
                        "seed": seed,
                        "score": 0.6 if fold == 0 else 0.4,
                        "seconds": 2.5,
                        "trials": trials,
                        "members": 3,
                        "search": 1,
                        "selection": 0.25,
                        "post": 1,
                        "repeat": 0.25,
                    }
                )
    return name


def test_explorer_embeds_23_arms_and_only_averages_complete_cases(tmp_path):
    runs = tmp_path / "runs.csv"
    name = _runs_csv(runs)
    target = tmp_path / "offline" / "explore.html"

    assert explore.generate(runs, target) == target

    page = target.read_text(encoding="utf-8")
    assert name not in page
    assert "<script src=" not in page
    assert '<link rel="stylesheet"' not in page
    payload = re.search(r'<script type="application/json" id="study-data">(.*?)</script>', page)
    assert payload
    data = json.loads(payload[1])
    assert tuple(data["arms"]) == ARMS
    assert len(data["arms"]) == 23 and len(NEW) == 5
    assert set(NEW) <= data["arms"].keys()
    dataset = data["datasets"][0]
    assert dataset["name"] == name
    assert data["cases"] == 6
    complete = {"cases": 6, "score": 0.5, "seconds": 15, "trials": 15, "members": 3}
    assert dataset["fits"] == {
        "trials": {"adaptive": complete, "fast": complete, "same_size": {"cases": 5}},
        "time": {
            "no_cost": dict(complete, trials=9),
            "uniform": dict(complete, trials=12),
            "fixed5": dict(complete, trials=13),
        },
    }


def test_cli_preserves_comparison_controls_and_explains_adaptive_methods(tmp_path, capsys):
    runs, target = tmp_path / "runs.csv", tmp_path / "explore.html"
    _runs_csv(runs)

    explore.main(["--runs", str(runs), "--out", str(target)])

    assert capsys.readouterr().out.strip() == str(target)
    page = target.read_text(encoding="utf-8")
    assert '$("arm").value = "adaptive";' in page
    assert '$("comparator").value = "fast";' in page
    for control in ("regime", "panel", "metric", "dataset", "cohort", "swap"):
        assert f'id="{control}"' in page
    assert "23 FLAML methods" in page
    assert "90% of the additional available coverage" in page
    assert "ranks extra candidates by their raw marginal coverage" in page
    assert "gives the hardest quarter its ordinary share" in page
    assert "five places, including when further coverage is zero" in page
    assert "computes and pays for the adaptive list length" in page
    assert "10 primary tests" in page
    assert "six measured native 15-trial stack fit times" in page
    assert "Test prediction and scoring are outside the budget." in page
    assert "a pooled gap of 2% or less" in page
    assert "six primary tests" not in page
