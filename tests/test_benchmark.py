import unittest

import numpy as np

from benchmark import expected_members
from fashion_mnist import selection_indices, training_indices
from report import summarize


class MembershipTests(unittest.TestCase):
    def test_best_two_are_kept_and_later_loss_cutoff_is_strict(self):
        losses = {"equal": 0.50, "best": 0.125, "second": 0.30, "eligible": 0.49, "worse": 0.51}
        self.assertEqual(expected_members(losses, losses), ["best", "second", "eligible"])
        self.assertEqual(expected_members(["best", "worse"], losses), ["best", "worse"])

    def test_one_candidate_cannot_build_a_stack(self):
        self.assertEqual(expected_members(["lgbm"], {"lgbm": 0.2}), [])


class SplitTests(unittest.TestCase):
    def test_selection_and_stratified_training_rows_are_disjoint(self):
        labels = np.tile(np.arange(10), 6_000)
        pool, selection = selection_indices(labels)
        train = training_indices(labels, pool, 12_000, seed=20)
        self.assertEqual(len(pool), 54_000)
        self.assertEqual(len(selection), 6_000)
        self.assertEqual(len(train), 12_000)
        self.assertEqual(len(np.intersect1d(train, selection)), 0)
        np.testing.assert_array_equal(np.bincount(labels[train]), np.full(10, 1_200))
        np.testing.assert_array_equal(train, training_indices(labels, pool, 12_000, seed=20))
        np.testing.assert_array_equal(pool, training_indices(labels, pool, 0, seed=20))


class ReportTests(unittest.TestCase):
    @staticmethod
    def run_result(case, selection, test, status="stack"):
        members = ["lgbm", "rf"] if status == "stack" else []
        return {
            "case": case,
            "seed": 20,
            "status": status,
            "members": members,
            "expected_members": members,
            "trial_sha256": "same-trials",
            "selection": {"accuracy": selection, "label_sha256": "selection-labels"},
            "test": {"accuracy": test, "macro_f1": test, "log_loss": 0.4, "label_sha256": "test-labels"},
            "retained_non_winners": ["rf"] if case.endswith("-on") else [],
            "fit_seconds": 1.0,
            "refitted_models": {
                "rf": {"selection": {"accuracy": 0.96}, "test": {"accuracy": 0.89}},
                "lgbm": {"selection": {"accuracy": 0.92}, "test": {"accuracy": 0.93}},
            },
        }

    def test_selection_uses_validation_and_heldout_delta_uses_strongest_refit(self):
        runs = [
            self.run_result("first", selection=0.95, test=0.91),
            self.run_result("second", selection=0.90, test=0.97),
            self.run_result("fallback", selection=1.0, test=1.0, status="fallback"),
        ]
        result = summarize(runs)
        self.assertEqual(result["validation_selected_case"], "first")
        self.assertEqual(runs[0]["comparison"]["validation_selected_single"], "rf")
        self.assertEqual(runs[0]["comparison"]["best_test_single"], "lgbm")
        self.assertAlmostEqual(result["cases"][0]["mean_test_delta_vs_best_single_pp"], -2)
        self.assertEqual(result["cases"][0]["test_losses_vs_best_single"], 1)
        self.assertIsNone(result["cases"][2]["mean_test_delta_vs_best_single_pp"])
        self.assertEqual(result["cases"][2]["test_wins_vs_best_single"], 0)

    def test_history_comparison_checks_traces_members_and_predictions(self):
        runs = [
            self.run_result("four-default-history-off", selection=0.95, test=0.95),
            self.run_result("four-default-history-on", selection=0.95, test=0.95),
        ]
        pair, = summarize(runs)["history_comparisons"]
        self.assertTrue(pair["same_search_trials"])
        self.assertTrue(pair["same_members"])
        self.assertTrue(pair["same_test_predictions"])
        self.assertEqual(pair["retained_off"], [])
        self.assertEqual(pair["retained_on"], ["rf"])
