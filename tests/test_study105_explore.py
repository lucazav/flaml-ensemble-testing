import csv
import json
import re

from benchmarks.study105 import CASES, explore, stats


def test_explorer_embeds_complete_and_partial_fits_safely(tmp_path):
    runs = tmp_path / "runs.csv"
    dataset_name = "Artifact </script><script>"
    with runs.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=stats.RUN_FIELDS)
        writer.writeheader()
        for arm, cases in (("regularized", CASES), ("repeat_reg", CASES[:-1])):
            for fold, seed in cases:
                writer.writerow(
                    {
                        "regime": "trials",
                        "panel": "confirm",
                        "key": "d01",
                        "name": dataset_name,
                        "metric": "log_loss",
                        "arm": arm,
                        "fold": fold,
                        "seed": seed,
                        "score": 0.6 if fold == 0 else 0.4,
                        "seconds": 2.5,
                        "trials": 15,
                        "members": 3,
                        "search": 1,
                        "selection": 0.5,
                        "post": 1,
                        "repeat": 0,
                    }
                )
    target = tmp_path / "offline" / "explore.html"
    assert explore.generate(runs, target) == target
    page = target.read_text(encoding="utf-8")
    assert dataset_name not in page
    assert "<script src=" not in page
    assert '<link rel="stylesheet"' not in page
    payload = re.search(r'<script type="application/json" id="study-data">(.*?)</script>', page)
    assert payload
    data = json.loads(payload[1])
    assert set(data["arms"]) == set(stats.ARMS)
    assert data["datasets"][0]["name"] == dataset_name
    assert data["datasets"][0]["fits"]["trials"] == {
        "regularized": {"cases": 6, "score": 0.5, "seconds": 15, "trials": 15, "members": 3},
        "repeat_reg": {"cases": 5},
    }
