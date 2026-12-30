"""Cross-check predictor content with all 44 previous training and evaluation inputs."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import independent_data as data
from . import portfolio_data, portfolio_run, timed, validation
from .portfolio_report import _table
from .run import _digest, _read_json, _write_json


def signature(X):
    """Fingerprint the multiset of marginal distributions, independent of row/column order."""
    columns = []
    for name in X:
        col = X[name]
        numbers = pd.to_numeric(col, errors="coerce")
        if numbers.isna().equals(col.isna()):
            values = numbers.to_numpy(dtype="<f8", na_value=np.nan).copy()
            values[values == 0] = 0
            values[np.isnan(values)] = np.nan
            raw = np.sort(values).tobytes()
        else:
            labels = col.astype("string").str.strip().str.lower().fillna("<missing>")
            hashes = pd.util.hash_array(labels.to_numpy(dtype=object))
            raw = np.sort(hashes).astype("<u8").tobytes()
        columns.append(hashlib.sha256(raw).hexdigest())
    return _digest(sorted(columns))


def previous():
    prior = {}
    for task in [*timed.BUDGETS, *validation.TASKS]:
        X, _, _, _ = portfolio_run._load_task(task, Path(".cache/openml"))
        prior[str(task)] = signature(X)
    for task in portfolio_data.load_manifest()["tasks"]:
        X, _, _, _ = portfolio_data.load_task(task["task_id"])
        prior[str(task["task_id"])] = signature(X)
    if len(prior) != 44:
        raise ValueError("Expected 29 evaluation and 15 development tasks")
    return prior


def screen(panel, prior):
    known = set(prior.values())
    current = {}
    for key, (_, X, _, _) in panel.items():
        digest = signature(X)
        if digest in known:
            raise ValueError(f"Matching predictor distributions for {key}")
        known.add(digest)
        current[key] = digest
    return current


def describe(panel):
    tasks = [record[0] for record in panel.values()]
    official = sum(t["split_source"] == "official" for t in tasks)
    lines = [
        "# Independent validation inputs",
        "",
        (
            f"All {len(tasks)} tasks use ten disjoint outer test folds. {official} use published "
            "partitions. Other tasks use shuffled folds with seed 701, stratified for classification. "
            "The overlap column counts test rows with at least one identical predictor vector on the "
            "training side of that split. No rows were removed to improve scores. To avoid unsupported "
            "characters in LightGBM, all arms use positional predictor names x0, x1, and so on. "
            "The original ordered names are stored in the manifest."
        ),
        "",
        (
            "The [frozen manifest](frozen.json) identifies the raw sources, exclusions, targets, hashes "
            "and row-level split digests. The [screen](screen.json) covers all 29 earlier test tasks and 15 "
            "portfolio development tasks. It compares all predictor distributions up to permutation of rows "
            "and columns, ignoring column names. It supplements the reserved identifiers, raw hashes and "
            "source review. Re-encoding, partial overlap and hidden source relationships can escape these "
            "checks. Interpret scores as random-fold interpolation under each collection's sampling design."
        ),
        "",
    ]
    for title, kind in [
        ("Binary classification", "binary"),
        ("Multiclass classification", "multiclass"),
        ("Regression", "regression"),
    ]:
        lines += [f"## {title}", ""]
        rows = []
        for r in tasks:
            if r["kind"] != kind:
                continue
            rows.append(
                [
                    r["key"],
                    f"[{r['name']}]({r['url']})",
                    r["target"],
                    r["rows"],
                    r["features"],
                    r["categorical"],
                    r["classes"] or "—",
                    r["rows_with_missing"],
                    r["split_source"],
                    f"{r['test_rows_with_train_match'] / r['rows']:.1%}",
                ]
            )
        lines += _table(
            [
                "Key",
                "Source",
                "Target",
                "Rows",
                "Features",
                "Categorical",
                "Classes",
                "Rows with gaps",
                "Folds",
                "Overlap",
            ],
            rows,
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-only", action="store_true")
    parser.add_argument("--rebuild-prior", action="store_true")
    args = parser.parse_args()
    prior_file = data.CACHE / "prior.json"
    if args.rebuild_prior or not prior_file.exists():
        _write_json(prior_file, previous())
    if not args.prior_only:
        panel = data.panel()
        prior = _read_json(prior_file, None)
        current = screen(panel, prior)
        _write_json(data.OUTPUT / "screen.json", {"prior": prior, "current": current})
        (data.OUTPUT / "SOURCES.md").write_text(describe(panel))


if __name__ == "__main__":
    main()
