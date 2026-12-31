"""Screen the panel and freeze identities, evaluation rules, software and partitions."""

import argparse
import importlib
import json
from collections import Counter
from pathlib import Path

from .. import independent_data, independent_sources
from ..confirm.panel import read
from ..study69.collect import manifest, signature
from ..study105.archive import require
from ..study105.collect import fingerprint, lock
from . import CACHE, CASES, HERE, OUT

GROUPS = {"openml": "po", "rdata": "pr", "uci": "pu"}
PRIOR = Path("results/confirm/frozen.json")
FROZEN = OUT / "frozen.json"


def identity():
    details = signature()
    paths = [
        PRIOR,
        HERE / "PROTOCOL.md",
        *HERE.glob("*.json"),
        *(HERE / f"{name}.py" for name in (*GROUPS, "__init__", "panel", "fit", "archive", "stats", "score")),
        *Path("benchmarks").glob("independent_*.py"),
        Path("benchmarks/data.py"),
        Path("benchmarks/advisor.py"),
        Path("benchmarks/confirm/panel.py"),
        Path("benchmarks/portfolio/sources.json"),
        Path("benchmarks/study69/stats.py"),
        Path("benchmark-constraints.txt"),
        *Path("flaml_portfolio").glob("*.py"),
        *(p for name in ("study105", "shortlist", "adaptive") for p in (HERE.parent / name).glob("*.py")),
    ]
    details["hashes"].update(fingerprint(paths))
    require(
        details["hash_seed"] == "0"
        and set(details["threads"].values()) == {"1"}
        and details["packages"]["flaml"] == "3.1.0",
        "Check software, thread counts and hash seed",
    )
    return details


def raw_categories(frame):
    """Do not carry a vocabulary learned on all rows across an outer split."""
    result = frame.copy()
    for col in result.select_dtypes(include="category"):
        result[col] = result[col].astype("string")
    return result


def prepare(groups):
    prior = read(PRIOR)
    known = prior["prior"] | prior["screen"]
    require(len(known) == 149, "Historical panel is incomplete")
    panel = {}
    for group in groups:
        source = importlib.import_module(f"benchmarks.prospective.{group}")
        folder = CACHE / group
        folder.mkdir(parents=True, exist_ok=True)
        for i, (meta, x, y, splits) in enumerate(source.build(folder), 1):
            key = f"{GROUPS[group]}{i:02d}"
            item = independent_data.prepare(
                key, meta["kind"], meta | {"group": group}, raw_categories(x), y, splits
            )
            m = item[0]
            if m["kind"] != "regression":
                require(
                    (m["classes"] == 2) == (m["kind"] == "binary") and m["min_class_count"] >= 12,
                    f"Class support for {key}",
                )
            require(m["test_rows_with_train_match"] * 10 <= m["rows"], f"Duplicate overlap for {key}")
            panel[key] = item
    inventory = {key: item[0] for key, item in panel.items()}
    independent_data.unique([*manifest().values(), *prior["manifest"].values(), *inventory.values()])
    return panel, {"manifest": inventory, "prior": known, "screen": independent_sources.screen(panel, known)}


def load(freeze=False):
    panel, details = prepare(GROUPS)
    require(len(panel) == 50 and len({m["kind"] for m, *_ in panel.values()}) == 3, "Expected 50 tasks")
    payload = details | {"code": identity(), "cases": CASES}
    if freeze:
        lock(FROZEN, payload)
    require(json.loads(json.dumps(payload)) == read(FROZEN), "Panel or software changed")
    return panel


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", nargs="+", choices=GROUPS)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    panel = prepare(args.inspect)[0] if args.inspect else load(args.freeze)
    for k, (m, *_) in panel.items():
        print(k, m["name"], m["metric"], m["rows"], m["features"], m["classes"], m["target"])
    print(Counter(r[0]["kind"] for r in panel.values()))
