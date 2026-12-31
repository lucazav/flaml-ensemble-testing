"""Refuse incomplete or incomparable fixed fits before timing calibration."""

import json
from collections import Counter

from . import collect
from .audit import _raw


def verify(storage, panel):
    expected = {
        (k, *case, arm)
        for k, m in panel.items()
        for case in collect.CASES
        for arm in collect.arms(m["metric"])
    }
    counts = Counter()
    for key, meta in sorted(panel.items()):
        for fold, seed in collect.CASES:
            rows = {}
            identity = (key, fold, seed)
            for arm in collect.arms(meta["metric"]):
                source = storage / key / f"{fold}-{seed}-{arm}-15.json"
                r = json.loads(source.read_text())
                if (r["key"], r["fold"], r["seed"], r["arm"], r["trials"]) != (*identity, arm, 15):
                    raise ValueError(f"Incorrect fixed trial identity at {source}")
                _raw(r, panel, storage.name, expected)
                rows[arm] = r
                counts["fits"] += 1
            if len({r["starts"] for r in rows.values()}) != 1:
                raise ValueError(f"Unpaired initialization for {identity}")
            a, b = rows["reference"], rows["fast"]
            if any(a[f] != b[f] for f in ("score", "members", "predictions")) or any(
                a["diagnostics"][f] != b["diagnostics"][f]
                for f in ("weights", "trial_ids", "base_path", "validation_vote", "validation_single")
            ):
                raise ValueError(f"Reference and accelerated selectors differ at {identity}")
            counts["identical_vote_pairs"] += 1
            if "scaled" in rows:
                a, b = rows["scaled"], rows["stack"]
                if a["dispatch"] != b["dispatch"]:
                    raise ValueError(f"Stack search dispatch differs at {identity}")
                counts["identical_stack_searches"] += 1
                counts["passthrough_changes"] += int(
                    a["diagnostics"]["stack"]["passthrough"] != b["diagnostics"]["stack"]["passthrough"]
                )
    if counts["fits"] != len(expected):
        raise ValueError("Incomplete panel")
    return dict(counts)


if __name__ == "__main__":
    print(verify(collect.configure(), collect.manifest()))
