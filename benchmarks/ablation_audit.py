"""Check the fixed-trial ablation archive before aggregating scores."""

from collections import Counter
from math import fsum, inf, isclose, nextafter

from flaml_portfolio.portfolio import LEARNERS

from . import ablation_run
from .portfolio_report import _hash, _nonnegative, _score_value
from .run import _digest
from .summary import TOLERANCE, _direction

SPLIT_FIELDS = ("data_fingerprint", "split_fingerprint", "train_rows", "test_rows")
SELECTOR_NAMES = ("azure", "greedy", "cap")


def _audit_configuration(raw):
    config = raw["configuration"]
    if raw["configuration_id"] != _digest(config):
        raise ValueError("Run configuration digest differs")
    workers = config["environment"]["workers"]
    if type(workers) is not int or not 1 <= workers <= 4 or config["matrix"] not in ("main", "smoke"):
        raise ValueError("Invalid run matrix or worker count")
    expected = ablation_run.configuration(workers, smoke=config["matrix"] == "smoke")
    if config["source_sha256"] != expected["source_sha256"]:
        raise ValueError("Training source digests differ from the current checkout")
    if config["environment"].keys() != expected["environment"].keys() or _digest(
        {key: value for key, value in config.items() if key != "environment"}
    ) != _digest({key: value for key, value in expected.items() if key != "environment"}):
        raise ValueError("Run configuration differs from the frozen design or artifact")
    return config


def _paired_value(seen, key, value, name):
    if seen.setdefault(key, value) != value:
        raise ValueError(f"Paired cases disagree on {name}")


def _audit_splits(row, data, outer, inner):
    data_digest, split_digest, train_rows, test_rows = (row[key] for key in SPLIT_FIELDS)
    if not (_hash(data_digest) and _hash(split_digest)) or any(
        type(count) is not int or count < 1 for count in (train_rows, test_rows)
    ):
        raise ValueError("Invalid data fingerprint, outer split fingerprint or row count")
    task, fold, seed = row["task_id"], row["fold"], row["seed"]
    _paired_value(data, task, data_digest, "data fingerprint")
    _paired_value(outer, (task, fold), (split_digest, train_rows, test_rows), "outer split")
    if row["status"] == "ok":
        digest = row["inner_digest"]
        if not _hash(digest):
            raise ValueError("Invalid inner split fingerprint")
        _paired_value(inner, (task, fold, seed), digest, "inner split")


def _audit_candidates(row):
    trials = row["n_trials"]
    if type(trials) is not int or trials != row["trials"]:
        raise ValueError("Completed trial count differs from the scheduled budget")
    starts = row["n_starts"]
    if type(starts) is not int or starts != row["prefix"]:
        raise ValueError("Dispatched start count differs from the scheduled prefix")

    candidates = row["candidates"]
    counts = [row[key] for key in ("n_candidates", "invalid_trials", "duplicate_trials")]
    if (
        any(type(count) is not int or count < 0 for count in counts)
        or sum(counts) != trials
        or not 1 <= len(candidates) == counts[0]
    ):
        raise ValueError("Candidate, invalid trial and duplicate trial counts do not account for the budget")
    if not _hash(row["pool_digest"]):
        raise ValueError("Invalid candidate pool fingerprint")

    ids, points = set(), set()
    metric = row["metric"]
    for trial, learner, point, loss in candidates:
        if (
            type(trial) is not int
            or not 0 <= trial < trials
            or trial in ids
            or learner != LEARNERS[trial % len(LEARNERS)]
            or not _hash(point)
            or point in points
            or not _score_value(loss, metric)
        ):
            raise ValueError("Invalid or duplicated candidate trial, learner, configuration or loss")
        ids.add(trial)
        points.add(point)
    if candidates != sorted(candidates, key=lambda candidate: (candidate[3], candidate[0])):
        raise ValueError("Candidate order differs from validation loss and trial ID order")
    best_loss = candidates[0][3]
    validation = 1 - best_loss if metric == "roc_auc" else best_loss
    if (
        type(row["single_id"]) is not int
        or row["single_id"] != candidates[0][0]
        or not _score_value(row["single_validation"], metric)
        or row["single_validation"] != validation
    ):
        raise ValueError("Native winner differs from the first candidate in validation order")
    if not _score_value(row["single_score"], metric):
        raise ValueError("Invalid native winner test score")
    return ids


def _audit_selector(row, variant, maximum, candidate_ids, *, capped):
    trajectory, positions = variant["trajectory"], variant["positions"]
    if (
        len(trajectory) != maximum
        or type(positions) is not int
        or not 1 <= positions <= maximum
        or any(type(trial) is not int or trial not in candidate_ids for trial in trajectory)
    ):
        raise ValueError("Invalid selection trajectory or retained prefix length")
    if capped and len(set(trajectory)) > 3:
        raise ValueError("Selection trajectory exceeds the three-member cap")
    counts = Counter(trajectory[:positions])
    members = variant["members"]
    if any(type(trial) is not int or type(count) is not int for trial, count in members) or members != [
        [trial, count] for trial, count in counts.items()
    ]:
        raise ValueError("Member counts differ from the weights implied by the retained prefix")

    metric = row["metric"]
    # Trapezoidal ROC integration can sum to the very next float above one.
    # Preserve the measured value, including for the exact validation gate audit.
    validation = variant["validation"]
    valid_inner = _score_value(validation, metric) or (
        metric == "roc_auc" and validation == nextafter(1.0, inf)
    )
    if not valid_inner or any(not _score_value(variant[key], metric) for key in ("score", "gated_score")):
        raise ValueError("Invalid selector validation or test score")
    single = row["single_validation"]
    gain = _direction(metric) * (variant["validation"] - single)
    use_vote = gain > 1e-15 + 1e-14 * abs(single)
    if variant["use_vote"] is not use_vote:
        raise ValueError("Validation gate differs from the recorded decision")
    if variant["gated_score"] != (variant["score"] if use_vote else row["single_score"]):
        raise ValueError("Invalid gated score for the selected predictor")
    return {str(trial) for trial in counts if trial != row["single_id"]}


def _audit_selector_pair(short, long, metric):
    if short["trajectory"] != long["trajectory"][:15]:
        raise ValueError("15-position trajectory differs from the first 15 picks of the 40-position replay")
    if long["positions"] <= 15 and any(
        short[key] != long[key] for key in ("positions", "validation", "score")
    ):
        raise ValueError("15-position and 40-position replays disagree on the same retained prefix")
    if _direction(metric) * (long["validation"] - short["validation"]) < -TOLERANCE:
        raise ValueError("Longer selector replay worsens the best validation score")


def _audit_timings(row, members_by_variant):
    refits = row["refit_seconds"]
    if set(refits) != set().union(*members_by_variant.values()) or any(
        not _nonnegative(seconds) for seconds in refits.values()
    ):
        raise ValueError("Extra refit times do not cover the union of selected non-winners")
    phases = [row["search_seconds"], row["native_refit_seconds"]]
    for name, members in members_by_variant.items():
        variant = row["variants"][name]
        extra = variant["extra_refit_seconds"]
        if not _nonnegative(extra) or not isclose(
            extra, fsum(refits[member] for member in members), rel_tol=0, abs_tol=TOLERANCE
        ):
            raise ValueError(f"Extra refit time does not reconstruct for {name}")
        phases.append(variant["selection_seconds"])
    wall = row["wall_fit_seconds"]
    phases.extend(refits.values())
    if any(not _nonnegative(seconds) for seconds in [*phases, wall]) or fsum(phases) > wall + TOLERANCE:
        raise ValueError("Search, native refit, selection and extra refit times exceed the measured fit time")


def _audit_outcome(row, case):
    if row["status"] == "failed":
        error = row["error"]
        if (
            row.keys() != case.keys() | set(SPLIT_FIELDS) | {"status", "error", "record_sha256"}
            or not isinstance(error.get("type"), str)
            or not error["type"]
            or not isinstance(error.get("message"), str)
        ):
            raise ValueError("Failed case lacks an error or contains results")
        return

    candidate_ids = _audit_candidates(row)
    variants = row["variants"]
    if variants.keys() != {f"{name}{positions}" for name in SELECTOR_NAMES for positions in (15, 40)}:
        raise ValueError("Missing or unexpected selector results")
    members_by_variant = {}
    for name in SELECTOR_NAMES:
        for positions in (15, 40):
            key = f"{name}{positions}"
            members_by_variant[key] = _audit_selector(
                row, variants[key], positions, candidate_ids, capped=name == "cap"
            )
        _audit_selector_pair(variants[f"{name}15"], variants[f"{name}40"], row["metric"])
    _audit_timings(row, members_by_variant)


def audit_run(raw: dict) -> None:
    """Reject corrupt or mismatched archives, allowing explicit failures in the schedule."""
    try:
        cases = ablation_run.expected_cases(_audit_configuration(raw))
        rows = raw["rows"]
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError(f"Invalid run configuration or archive structure: {error}") from error
    if not isinstance(rows, list) or len(rows) != len(cases):
        raise ValueError(f"Case coverage differs from the {len(cases)} scheduled searches")

    data, outer, inner = {}, {}, {}
    for row, case in zip(rows, cases, strict=True):
        try:
            ablation_run.validate_identity(row, case)
            _audit_splits(row, data, outer, inner)
            _audit_outcome(row, case)
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as error:
            identity = {key: case[key] for key in ("task_id", "fold", "seed", "trials", "prefix")}
            raise ValueError(f"Invalid case {identity}: {error}") from error
