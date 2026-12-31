"""Reproduce the two separately calibrated blocks and enforce their boundaries."""

import json

import pytest

from benchmarks.run import _digest
from benchmarks.study69.archive import lines
from benchmarks.study69.collect import OUT, manifest
from benchmarks.study69.supplement import EXTRA, KEYS, LIMIT, resolve


def test_supplement_replays_and_keeps_all_paired_controls():
    primary = [r for r in lines(OUT / "probes.jsonl.gz") if r["key"] in KEYS]
    extras = lines(EXTRA / "probes.jsonl.gz")
    plans = lines(EXTRA / "schedule.jsonl.gz")
    version = _digest(json.loads((OUT / "environment.json").read_bytes()))
    info = manifest()
    rows = resolve(primary, extras, plans, info, version)
    assert len(rows) == 126
    assert {r["key"] for r in rows} == set(KEYS)
    anchors = [r for r in rows if r["arm"] == "stack"]
    assert len(anchors) == 12
    assert all(r["seconds"] == r["budget"] and r["trials"] == LIMIT for r in anchors)
    with pytest.raises(ValueError, match="Repeated measurement"):
        resolve(primary, extras + [extras[0]], plans, info, version)
    plans[0]["counts"][0] += 1
    with pytest.raises(ValueError, match="Allocation mismatch"):
        resolve(primary, extras, plans, info, version)
