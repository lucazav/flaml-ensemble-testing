"""Verify the sealed choices and optionally recompute every selected score from probabilities."""

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import LabelEncoder

from ..improvements.pilot import prediction_digest
from ..study69.audit import _STARTS
from .panel import LOCK, OUT, load, read, sha
from .runner import SCHEDULE, audit, selected


def evidence(rows):
    for job, row in rows.items():
        _key, _fold, _seed, arm, n = job
        if row["starts"] != _STARTS[row["metric"]]:
            raise ValueError(f"Different starting points for {job}")
        stages = [row[s] for s in ("search", "selection", "post")]
        if not math.isclose(sum(stages), row["seconds"]) or min(stages) < 0:
            raise ValueError(f"Inconsistent elapsed times for {job}")
        info = row["detail"]
        if arm == "fast":
            weights = info["weights"]
            ids = info["trial_ids"]
            if (
                info["selector"] != "accelerated"
                or not math.isclose(sum(weights), 1.0)
                or min(weights) <= 0
                or min(ids) < 0
                or max(ids) >= n
                or len(ids) != len(set(ids))
                or len(ids) != len(weights)
                or not 1 <= row["members"] <= len(ids)
            ):
                raise ValueError(f"Invalid membership for {job}")
        else:
            expected = ("Pipeline", 2000) if arm == "scaled" else ("LogisticRegression", 100)
            if (
                (info["meta_learner"], info["max_iter"]) != expected
                or type(info["passthrough"]) is not bool
                or len(info["learners"]) != row["members"]
                or not 2 <= row["members"] <= 3
            ):
                raise ValueError(f"Unexpected stack for {job}")


def recompute(path, selected_scores, rows):
    """Use sklearn metrics directly as a separate check on the scoring helper."""
    panel = load()
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {"-".join(map(str, job)) for job in selected_scores}:
            raise ValueError("Missing or unexpected probability arrays")
        for job, score in selected_scores.items():
            key, fold, *_ = job
            meta, _, labels, splits = panel[key]
            train, test = splits[fold]
            target = LabelEncoder().fit(labels[train]).transform(labels[test])
            p = archive["-".join(map(str, job))]
            if p.shape != (len(test), meta["classes"]) or prediction_digest(p) != rows[job]["predictions"]:
                raise ValueError(f"Invalid predictions for {job}")
            value = log_loss(target, p) if meta["kind"] == "multiclass" else roc_auc_score(target, p[:, 1])
            if not math.isclose(score, value, abs_tol=1e-12, rel_tol=0):
                raise ValueError(f"Score disagreement for {job}")


def verify(probabilities=None):
    lock = read(LOCK)
    for path, digest in lock["code"]["hashes"].items():
        if sha(Path(path)) != digest:
            raise ValueError(f"Frozen file has changed: {path}")
    plans, rows = audit()
    evidence(rows)
    recorded = read(OUT / "scores.json")
    scores = {tuple(row[:-1]): row[-1] for row in recorded["scores"]}
    choices = {k for _, k in selected(plans)}
    if (
        choices != scores.keys()
        or len(scores) != len(recorded["scores"])
        or recorded["schedule"] != sha(SCHEDULE)
    ):
        raise ValueError("Score list differs from sealed plan")
    if probabilities:
        recompute(probabilities, scores, rows)
    print("Fits", len(rows), "unused calibration fits", len(rows) - len(choices))
    print("Selected", Counter(k[3] for k in choices))
    print("Unused fit seconds", round(math.fsum(rows[k]["seconds"] for k in rows.keys() - choices), 3))
    if probabilities:
        print("Individually verified scores", len(scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probabilities", type=Path)
    verify(parser.parse_args().probabilities)
