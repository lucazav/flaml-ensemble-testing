"""Screen new classification sources and seal their identities before fitting."""

import argparse
import hashlib
import importlib
import json
from collections import Counter
from pathlib import Path

from .. import independent_data as data
from .. import independent_sources
from ..study69.collect import manifest as earlier
from ..study69.collect import signature

HERE = Path("benchmarks/confirm")
OUT = Path("results/confirm")
CACHE = Path(".cache/confirm")
LOCK = OUT / "frozen.json"
GROUPS = {"uci": "u", "rdata": "d", "openml": "o"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def persist(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, allow_nan=False, sort_keys=True, indent=2) + "\n"
    if path.exists() and path.read_text() != raw:
        raise ValueError(f"Refusing to overwrite {path} with a different result")
    path.write_text(raw)


def code():
    value = signature()
    files = [HERE / f"{stem}.py" for stem in (*GROUPS, "panel", "runner", "analysis")] + [
        *sorted(HERE.glob("*.json")),
        HERE / "PROTOCOL.md",
        Path("benchmarks/study69/schedule.py"),
        Path("benchmarks/study69/audit.py"),
        Path("benchmarks/advisor.py"),
        Path("benchmark-constraints.txt"),
        Path("pyproject.toml"),
        *sorted(Path("flaml_portfolio").glob("*.py")),
        Path("benchmarks/study69/stats.py"),
        Path("benchmarks/independent_data.py"),
        Path("benchmarks/independent_sources.py"),
        Path("benchmarks/portfolio/sources.json"),
        Path("results/independent/screen.json"),
    ]
    value["hashes"].update({str(p): sha(p) for p in files})
    if (
        value["packages"]["flaml"] != "3.1.0"
        or set(value["threads"].values()) != {"1"}
        or value["hash_seed"] != "0"
    ):
        raise ValueError("Check FLAML version, thread settings and hash seed")
    return value


def prepare(groups):
    panel = {}
    rejected = {}
    for group in groups:
        source = importlib.import_module(f"benchmarks.confirm.{group}")
        folder = CACHE / group
        folder.mkdir(parents=True, exist_ok=True)
        for i, (meta, x, y, splits) in enumerate(source.build(folder), 1):
            key = f"{GROUPS[group]}{i:02d}"
            item = data.prepare(key, meta["kind"], meta | {"group": group}, x, y, splits)
            info = item[0]
            if info["kind"] not in ("binary", "multiclass") or (info["classes"] == 2) != (
                info["kind"] == "binary"
            ):
                raise ValueError(f"Inconsistent class counts for {key}")
            if info["min_class_count"] < 12:
                rejected[key] = [info["name"], "Insufficient support", info["min_class_count"]]
            elif info["test_rows_with_train_match"] * 10 > info["rows"]:
                rejected[key] = [
                    info["name"],
                    "Duplicate overlap",
                    info["test_rows_with_train_match"],
                    info["rows"],
                ]
            else:
                panel[key] = item
    prior = read("results/independent/screen.json")
    known = prior["prior"] | prior["current"] | read("results/specialists/large.json")["screen"]
    if len(known) != 113:
        raise ValueError("Historical screen is incomplete")
    manifest = {k: v[0] for k, v in panel.items()}
    data.unique([*earlier().values(), *manifest.values()])
    return panel, {
        "manifest": manifest,
        "excluded": rejected,
        "prior": known,
        "screen": independent_sources.screen(panel, known),
    }


def load(freeze=False):
    panel, details = prepare(GROUPS)
    counts = Counter(r[0]["kind"] for r in panel.values())
    if not counts["multiclass"] >= 2 * counts["binary"] > 0:
        raise ValueError(f"Unbalanced sample {counts}")
    lock = dict(details, code=code())
    if freeze:
        persist(LOCK, lock)
    if read(LOCK) != json.loads(json.dumps(lock)):
        raise ValueError("Data, protocol, environment or code has changed")
    return panel


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--inspect", nargs="+", choices=GROUPS)
    args = ap.parse_args()
    if args.inspect:
        panel, details = prepare(args.inspect)
        print("Excluded", details["excluded"])
    else:
        panel = load(args.freeze)
    for k, (m, *_) in panel.items():
        print(
            k, m["name"], m["rows"], m["features"], m["classes"], m["target"], m["test_rows_with_train_match"]
        )
    print(Counter(r[0]["kind"] for r in panel.values()))
