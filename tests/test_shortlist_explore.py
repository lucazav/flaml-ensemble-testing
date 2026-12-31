import csv
import json
import re

from benchmarks.shortlist import ARMS, CASES, NEW, explore
from benchmarks.study105.stats import RUN_FIELDS


def _runs_csv(path):
    name = "Synthetic dataset </script><script>"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RUN_FIELDS)
        writer.writeheader()
        for regime, arm, cases, trials in (
            ("trials", "top5", CASES, 15),
            ("trials", "fast", CASES, 15),
            ("trials", "screen5", CASES[:-1], 15),
            ("time", "vote5", CASES, 9),
            ("time", "top8", CASES, 12),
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


def test_explorer_embeds_all_methods_and_keeps_incomplete_fits_out_of_scores(tmp_path):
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
    assert len(data["arms"]) == 18
    assert tuple(data["arms"]) == ARMS
    assert set(NEW) <= data["arms"].keys()
    dataset = data["datasets"][0]
    assert dataset["name"] == name
    complete = {"cases": 6, "score": 0.5, "seconds": 15, "trials": 15, "members": 3}
    assert dataset["fits"] == {
        "trials": {"top5": complete, "fast": complete, "screen5": {"cases": 5}},
        "time": {"vote5": dict(complete, trials=9), "top8": dict(complete, trials=12)},
    }


def test_cli_sets_shortlist_defaults_and_documents_budgets(tmp_path, capsys):
    runs, target = tmp_path / "runs.csv", tmp_path / "explore.html"
    _runs_csv(runs)
    explore.main(["--runs", str(runs), "--out", str(target)])
    assert capsys.readouterr().out.strip() == str(target)

    page = target.read_text(encoding="utf-8")
    assert '$("arm").value = "top5";' in page
    assert '$("comparator").value = "fast";' in page
    assert "18 FLAML methods" in page
    assert "10 primary tests" in page
    assert "offline replay" in page
    assert "Test prediction and scoring are outside the budget." in page
    assert 'id="cohort"' in page and 'id="swap"' in page
    assert "six primary tests" not in page
