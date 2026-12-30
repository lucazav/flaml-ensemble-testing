"""Build the offline paired comparison from audited task scores."""

import argparse
import csv
import json
from pathlib import Path


def dataset(directory):
    manifest = json.loads((directory / "frozen.json").read_bytes())["manifest"]
    panel = {}
    for key, meta in manifest.items():
        fields = ("name", "metric", "rows", "features", "test_rows_with_train_match")
        panel[key] = {k: meta[k] for k in fields} | {"values": {}}
    with (directory / "tasks.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["arm"] in {"J", "U"} or int(row["ok"]) != 30:
                continue
            values = panel[row["key"]]["values"].setdefault(row["level"], {})
            if row["arm"] in values:
                raise ValueError(f"Duplicate observation for {row['key']}/{row['level']}/{row['arm']}")
            values[row["arm"]] = [
                float(row[k]) for k in ("seconds", "trials", "score", "seed_42", "seed_137", "seed_2026")
            ]
    return panel


def render(panel):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps(panel, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    return template.replace("__PANEL_DATA__", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/independent"))
    directory = parser.parse_args().input
    (directory / "explore.html").write_text(render(dataset(directory)), encoding="utf-8")


if __name__ == "__main__":
    main()
