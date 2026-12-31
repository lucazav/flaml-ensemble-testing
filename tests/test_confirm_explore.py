import json
from itertools import product

from benchmarks.confirm import analysis, explore
from benchmarks.study69 import stats


def make_reports(out):
    tasks = (
        {
            "key": "d01",
            "name": "<Multiclass one>",
            "metric": "log_loss",
            "classes": 3,
            "url": "https://example.test/d01",
        },
        {
            "key": "d02",
            "name": "Multiclass two",
            "metric": "log_loss",
            "classes": 4,
            "url": "https://example.test/d02",
        },
        {
            "key": "d03",
            "name": "Binary example",
            "metric": "roc_auc",
            "classes": 2,
            "url": "javascript:alert(1)",
        },
    )
    sources = [
        task
        | {"rows": 120, "features": 5, "group": "rdata", "target": "label", "notes": "Example </script> data"}
        for task in tasks
    ]
    stats._write_csv(out / "sources.csv", sources, sources[0].keys())
    observations = []
    for (fold, seed), regime, arm, task in product(
        sorted(stats.CASES), ("trials", "time"), ("stack", "scaled", "fast"), tasks
    ):
        score = {"stack": 0.5, "scaled": 0.4, "fast": 0.31}[arm]
        if task["metric"] == "roc_auc":
            score = 1.0 - score
        seconds = 1.1 if regime == "time" and task["key"] == "d02" and arm == "fast" else 1.0
        observations.append(
            {
                "key": task["key"],
                "name": task["name"],
                "metric": task["metric"],
                "regime": regime,
                "arm": arm,
                "fold": fold,
                "seed": seed,
                "score": score,
                "seconds": seconds,
                "trials": 15,
                "members": 3,
                "warnings": 0,
            }
        )
    pairs, seeds = stats._dataset_pairs(*stats._group_runs(observations))
    allowed = {"stack", "scaled", "fast"}
    pairs, seeds = (
        [row for row in table if {row["arm"], row["comparator"]} <= allowed] for table in (pairs, seeds)
    )
    summaries = analysis.compare(pairs)
    columns = list(dict.fromkeys(field for row in summaries for field in row))
    stats._write_csv(out / "comparisons.csv", summaries, columns)
    stats._write_csv(out / "datasets.csv", pairs, stats.DATASET_FIELDS)
    stats._write_csv(out / "seeds.csv", seeds, stats.SEED_FIELDS)


def unpack(data, name):
    fields, records = data[name]
    return [dict(zip(fields, row, strict=True)) for row in records]


def test_explorer_embeds_primary_tests_and_scope_controls(tmp_path):
    make_reports(tmp_path)
    target = explore.generate(tmp_path)
    page = target.read_text(encoding="utf-8")
    assert target == tmp_path / "explore.html"
    assert '<option value="fast:stack" selected>' in page
    assert '<option value="log_loss" selected>' in page
    assert '<option value="trials" selected>' in page
    assert "Four primary multiclass comparisons" in page
    assert "exploratory" not in page
    assert "rmse" not in page
    assert "<script src=" not in page
    assert "<Multiclass one>" not in page
    assert "Example </script> data" not in page
    payload = page.split('<script id="study-data" type="application/json">', 1)[1].split("</script>", 1)[0]
    data = json.loads(payload)
    assert data["tasks"]["d01"]["source"] == "https://example.test/d01"
    assert data["tasks"]["d03"]["source"] is None
    assert data["tasks"]["d02"]["notes"] == "Example </script> data"

    comparisons = unpack(data, "comparisons")
    primary = [row for row in comparisons if row["holm_family_size"] == 4]
    assert {(row["comparator"], row["regime"], row["cohort"]) for row in primary} == {
        (control, regime, cohort)
        for control in ("stack", "scaled")
        for regime, cohort in (("trials", "fixed"), ("time", "matched"))
    }
    assert all(row["scope"] == "log_loss" and row["arm"] == "fast" and row["holm_p"] > 0 for row in primary)
    assert all(row["mean_improvement"] > 0 and row["mean_ci95_low"] > 0 for row in primary)
    assert {row["scope"] for row in comparisons} == {"all", "log_loss", "roc_auc"}
    timed = [
        row
        for row in unpack(data, "datasets")
        if (row["regime"], row["arm"], row["comparator"]) == ("time", "fast", "stack")
    ]
    assert {row["key"]: row["matched_time"] for row in timed} == {"d01": True, "d02": False, "d03": True}
    assert {row["seed"] for row in unpack(data, "seeds")} == {42, 137, 2026}
