"""Summarize paired results and select a stack using validation accuracy."""

import csv
from collections import defaultdict
from statistics import mean


def best_single(models, split):
    return max(sorted(models), key=lambda learner: models[learner][split]["accuracy"])


def select_case(by_case):
    scores = {
        name: mean(run["selection"]["accuracy"] for run in runs)
        for name, runs in by_case.items()
        if all(run["status"] == "stack" for run in runs)
    }
    return max(sorted(scores), key=scores.__getitem__) if scores else None


def history_comparisons(by_case):
    comparisons = []
    for case, runs in by_case.items():
        if not case.endswith("-history-off"):
            continue
        with_history = by_case.get(case.removesuffix("-off") + "-on", [])
        by_seed = {run["seed"]: run for run in with_history}
        for off in runs:
            if off["seed"] not in by_seed:
                continue
            on = by_seed[off["seed"]]
            comparisons.append({
                "seed": off["seed"],
                "history_off": off["case"],
                "history_on": on["case"],
                "same_search_trials": off["trial_sha256"] == on["trial_sha256"],
                "same_members": off["members"] == on["members"],
                "same_selection_predictions": off["selection"]["label_sha256"] == on["selection"]["label_sha256"],
                "same_test_predictions": off["test"]["label_sha256"] == on["test"]["label_sha256"],
                "test_log_loss_delta_on_minus_off": on["test"]["log_loss"] - off["test"]["log_loss"],
                "retained_off": off["retained_non_winners"],
                "retained_on": on["retained_non_winners"],
            })
    return comparisons


def summarize(runs):
    by_case = defaultdict(list)
    test_single_by_seed = defaultdict(list)
    for run in runs:
        by_case[run["case"]].append(run)

    selected = select_case(by_case)
    for run in runs:
        refits = run["refitted_models"]
        validation_single = best_single(refits, "selection")
        test_single = best_single(refits, "test")
        best_test_accuracy = refits[test_single]["test"]["accuracy"]
        test_single_by_seed[run["seed"]].append(best_test_accuracy)
        run["comparison"] = {
            "validation_selected_single": validation_single,
            "best_test_single": test_single,
            "test_delta_vs_validation_selected_single_pp": 100 * (
                run["test"]["accuracy"] - refits[validation_single]["test"]["accuracy"]
            ),
            "test_delta_vs_best_single_pp": 100 * (run["test"]["accuracy"] - best_test_accuracy),
        }

    cases = []
    for name, group in by_case.items():
        stacks = [run for run in group if run["status"] == "stack"]
        deltas = [run["comparison"]["test_delta_vs_best_single_pp"] for run in stacks]
        grid_deltas = [
            100 * (run["test"]["accuracy"] - max(test_single_by_seed[run["seed"]])) for run in stacks
        ]
        cases.append({
            "case": name,
            "selected_on_validation": name == selected,
            "runs": len(group),
            "stacks_built": len(stacks),
            "member_counts": sorted({len(run["members"]) for run in group}),
            "membership_matches_rule": all(run["members"] == run["expected_members"] for run in group),
            "mean_selection_accuracy": mean(run["selection"]["accuracy"] for run in group),
            "mean_test_accuracy": mean(run["test"]["accuracy"] for run in group),
            "mean_test_macro_f1": mean(run["test"]["macro_f1"] for run in group),
            "mean_test_log_loss": mean(run["test"]["log_loss"] for run in group),
            "mean_test_delta_vs_best_single_pp": mean(deltas) if stacks else None,
            "mean_test_delta_vs_best_single_in_grid_pp": mean(grid_deltas) if stacks else None,
            "test_wins_vs_best_single": sum(delta > 0 for delta in deltas),
            "test_ties_vs_best_single": sum(delta == 0 for delta in deltas),
            "test_losses_vs_best_single": sum(delta < 0 for delta in deltas),
            "mean_fit_seconds": mean(run["fit_seconds"] for run in group),
        })
    return {
        "validation_selected_case": selected,
        "cases": cases,
        "history_comparisons": history_comparisons(by_case),
    }


def write_csv(path, cases):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cases[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases)
