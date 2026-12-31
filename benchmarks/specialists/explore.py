"""Build the offline results explorer from the two audited panels."""

import csv
import json
from pathlib import Path

from .report import OUT, manifest
from .tables import LABELS


def payload(phase):
    tasks = {
        key: {k: item[k] for k in ("name", "url", "rows", "metric", "target")} | {"values": {}}
        for key, item in manifest(phase).items()
    }
    with (OUT / f"{phase}-datasets.csv").open(newline="", encoding="utf-8") as src:
        for row in csv.DictReader(src):
            block = tasks[row["key"]]["values"].setdefault(row["regime"] + row["size"], {})
            if row["arm"] in block:
                raise ValueError("Duplicate comparison row")
            block[row["arm"]] = [
                float(row[k]) for k in ("score", "seed_42", "seed_137", "seed_2026", "seconds", "trials")
            ]
    for item in tasks.values():
        expected = set("ABCDEGH" if item["metric"] == "rmse" else "ABCDEFGH")
        if len(item["values"]) != 6 or any(set(block) != expected for block in item["values"].values()):
            raise ValueError(f"Incomplete grid for {item['name']}")
        if not item["url"].startswith(("https://", "http://")):
            raise ValueError("Expected public source link")
    return tasks


def render(panels):
    template = Path(__file__).with_suffix(".html").read_text()
    content = json.dumps({"panels": panels, "labels": LABELS}, separators=(",", ":"), allow_nan=False)
    return template.replace("__RESULTS__", content.replace("<", r"\u003c"))


if __name__ == "__main__":
    (OUT / "explore.html").write_text(render({p: payload(p) for p in ("large", "dev")}))
