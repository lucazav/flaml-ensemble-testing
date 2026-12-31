import json

from benchmarks.study69 import collect, explore
from benchmarks.study69.stats import CASES, write_reports


def test_explorer_embeds_complete_and_ineligible_pairs(tmp_path, monkeypatch):
    tasks = {
        "b01": {"name": "<Example classification>", "rows": 120, "url": "https://example.org/b01"},
        "r01": {"name": "Example regression", "rows": 320, "url": "javascript:alert(1)"},
    }
    monkeypatch.setattr(collect, "manifest", lambda: tasks)
    observations = []
    for regime in ("trials", "time"):
        for key, meta in tasks.items():
            binary = key == "b01"
            for fold, seed in sorted(CASES):
                for arm in ("stack", "bootstrap"):
                    vote = arm == "bootstrap"
                    score = (0.906 if vote else 0.9) if binary else (0.01 if vote else 0)
                    time = 1.0 if not vote else (1.03 if binary else 1.10)
                    observations.append(
                        {
                            "regime": regime,
                            "key": key,
                            "arm": arm,
                            "metric": "roc_auc" if binary else "rmse",
                            "name": meta["name"],
                            "fold": fold,
                            "seed": seed,
                            "score": score,
                            "seconds": time,
                            "trials": 15,
                            "members": 3,
                            "warnings": 0,
                        }
                    )
    write_reports(observations, tmp_path)
    output = explore.generate(tmp_path)
    assert output == tmp_path / "explore.html"
    html = output.read_text(encoding="utf-8")
    assert "<Example classification>" not in html
    assert "<script src=" not in html
    assert "../improvements/REPORT.md" in html
    payload = html.split('<script id="study-data" type="application/json">', 1)[1].split("</script>", 1)[0]
    data = json.loads(payload)
    assert data["tasks"]["b01"]["source"] == "https://example.org/b01"
    assert data["tasks"]["r01"]["source"] is None
    fields, records = data["datasets"]
    contrasts = [dict(zip(fields, row, strict=True)) for row in records]
    paired = [
        row
        for row in contrasts
        if (row["regime"], row["arm"], row["comparator"]) == ("time", "bootstrap", "stack")
    ]
    assert [row["matched_time"] for row in paired] == [True, False]
    assert paired[1]["margin_units"] == "−∞"
    assert paired[0]["name"] == "<Example classification>"
    fields, records = data["seeds"]
    assert {row[fields.index("seed")] for row in records} == {42, 137, 2026}
