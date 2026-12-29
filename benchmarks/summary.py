"""Aggregate paired results on their natural metric scales."""

from statistics import mean

METHODS = ("baseline", "single", "vote", "auto")
COMPARISONS = METHODS[1:]
TOLERANCE = 1e-10


def _direction(metric):
    return {"roc_auc": 1, "log_loss": -1, "rmse": -1}[metric]


def _win_tie_loss(deltas):
    return {
        "wins": sum(delta > TOLERANCE for delta in deltas),
        "ties": sum(abs(delta) <= TOLERANCE for delta in deltas),
        "losses": sum(delta < -TOLERANCE for delta in deltas),
    }


def _mean_fields(rows):
    return {key: mean(row[key] for row in rows) for key in rows[0]}


def _ranks(scores, direction):
    ranks = {}
    for method in scores:
        relative = [(scores[other] - scores[method]) * direction for other in scores if other != method]
        counts = _win_tie_loss(relative)
        ranks[method] = 1.0 + counts["wins"] + counts["ties"] / 2
    return ranks


def summarize(tasks, records, folds):
    """Use complete pairs within each task and weight complete tasks equally overall."""
    per_task = []
    successful = [record for record in records if record["status"] == "ok"]
    for task in tasks:
        task_id = task["task_id"]
        rows = [record for record in successful if record["task_id"] == task_id]
        direction = _direction(task["metric"])
        result = {"task_id": task_id, "completed_folds": len(rows), "expected_folds": len(folds)}
        per_task.append(result)
        if not rows:
            continue
        result["means"] = _mean_fields([row["scores"] for row in rows])
        result["comparisons"] = {}
        for method in COMPARISONS:
            deltas = [direction * (row["scores"][method] - row["scores"]["baseline"]) for row in rows]
            result["comparisons"][method] = {"mean_delta": mean(deltas), **_win_tie_loss(deltas)}
        result["mean_ranks"] = _mean_fields([_ranks(row["scores"], direction) for row in rows])
        result["mean_seconds"] = _mean_fields([row["seconds"] for row in rows])
        result["mean_model_counts"] = _mean_fields([row["model_counts"] for row in rows])
        result["mean_selection_positions"] = mean(row["selection_positions"] for row in rows)
        result["mean_repeated_selections"] = mean(row["repeated_selections"] for row in rows)
        result["auto_vote_folds"] = sum(row["chosen_strategy"] == "vote" for row in rows)
        result["baseline_agreement"] = {
            key: sum(row["baseline_agreement"][key] for row in rows)
            for key in ("same_learner", "same_score", "same_predictions")
        }

    complete = [task for task in per_task if task["completed_folds"] == task["expected_folds"]]
    totals = {
        "completed_folds": len(successful),
        "expected_folds": len(tasks) * len(folds),
        "complete_tasks": len(complete),
        "expected_tasks": len(tasks),
        "fold_win_tie_loss": {
            method: {
                count: sum(task["comparisons"][method][count] for task in per_task if task["completed_folds"])
                for count in ("wins", "ties", "losses")
            }
            for method in COMPARISONS
        },
        "task_win_tie_loss": {
            method: _win_tie_loss([task["comparisons"][method]["mean_delta"] for task in complete])
            for method in COMPARISONS
        },
    }
    if complete:
        totals["mean_ranks"] = _mean_fields([task["mean_ranks"] for task in complete])
    if successful:
        totals["mean_seconds"] = _mean_fields([row["seconds"] for row in successful])
        totals["mean_model_counts"] = _mean_fields([row["model_counts"] for row in successful])
        totals["mean_selection_positions"] = mean(row["selection_positions"] for row in successful)
        totals["mean_repeated_selections"] = mean(row["repeated_selections"] for row in successful)
        totals["auto_vote_folds"] = sum(row["chosen_strategy"] == "vote" for row in successful)
        totals["baseline_agreement"] = {
            key: sum(row["baseline_agreement"][key] for row in successful)
            for key in ("same_learner", "same_score", "same_predictions")
        }
    return {"tolerance": TOLERANCE, "by_task": per_task, "overall": totals}
