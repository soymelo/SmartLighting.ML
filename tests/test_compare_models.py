"""Confere cobertura das comparações, agregação e critérios de escolha."""

import json
import unittest
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from experiment_fixtures import small_experiment
from smartlighting_ml.compare_models import compare_experiment, rank_candidates, validate_selection_report
from smartlighting_ml.evaluate import calculate_metrics


class ExperimentComparisonTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = small_experiment()
        self.root, self.experiment, self.processed = self.fixture.__enter__()
        self.addCleanup(self.fixture.__exit__, None, None, None)

    def test_all_seeds_and_cross_scenarios_use_only_validation(self) -> None:
        start = datetime(2025, 1, 3, 3, tzinfo=UTC)
        end = start + timedelta(days=1)
        def metrics(rows, predictions):
            self.assertTrue(all(start <= row["prediction_at_utc"] < end for row in rows))
            return calculate_metrics(rows, predictions)
        with patch("smartlighting_ml.compare_models.calculate_metrics", side_effect=metrics):
            report = compare_experiment(self.processed, self.experiment)
        self.assertEqual(len(report["datasets"]), 6)
        self.assertEqual(len(report["results"]), 12)
        self.assertEqual(len(report["baseline_results"]), 18)
        self.assertFalse(report["final_test_used"])
        self.assertEqual(validate_selection_report(report, self.experiment), report["selected_scenario"])
        for aggregate in report["aggregates"].values():
            self.assertEqual(aggregate["cells"], 6)
            self.assertEqual([item["seed"] for item in aggregate["by_seed"]], [42, 43, 44])
            self.assertIsNotNone(aggregate["metrics"]["brier"]["sample_std_across_seed_means"])

    def test_learning_curve_keeps_validation_fixed_and_selects_full_training_only(self) -> None:
        report = compare_experiment(self.processed, self.experiment, include_learning_curve=True)
        self.assertEqual(len(report["results"]), 24)
        self.assertEqual({item["training_days"] for item in report["results"]}, {1, 2})
        self.assertEqual({item["validation_examples"] for item in report["results"]}, {576})
        selected, aggregates = rank_candidates(
            [item for item in report["results"] if item["training_days"] == 2], self.experiment,
        )
        self.assertEqual(report["selected_scenario"], selected)
        self.assertEqual(report["aggregates"], aggregates)

    def test_directory_identity_must_match_metadata(self) -> None:
        path = self.processed / "development/seed_42/metadata.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        metadata["seed"] = 43
        path.write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "diretório esperado"):
            compare_experiment(self.processed, self.experiment)

    def matrix(self):
        return [
            {"trained_on": candidate, "evaluated_on": scenario, "seed": seed, "training_days": 2,
             "metrics": {"brier": 0.2, "mae": 1.0, "rmse": 1.0}}
            for candidate in ("development", "persistent_activity")
            for scenario in ("development", "persistent_activity")
            for seed in (42, 43, 44)
        ]

    def test_ranking_uses_every_seed_and_equal_scenario_weights(self) -> None:
        results = self.matrix()
        for item in results:
            item["metrics"]["brier"] = (
                {42: 0.1, 43: 0.2, 44: 0.3}[item["seed"]]
                if item["trained_on"] == "development" else 0.21
            )
        chosen, summary = rank_candidates(results, self.experiment)
        self.assertEqual(chosen, "development")
        self.assertAlmostEqual(summary["development"]["metrics"]["brier"]["mean"], 0.2)
        self.assertAlmostEqual(summary["development"]["metrics"]["brier"]["sample_std_across_seed_means"], 0.1)
        for item in results:
            if item["trained_on"] == "development" and item["seed"] == 44:
                item["metrics"]["brier"] = 0.6
        self.assertEqual(rank_candidates(results, self.experiment)[0], "persistent_activity")

    def test_exact_ties_use_mae_then_declared_candidate_order(self) -> None:
        results = self.matrix()
        self.assertEqual(rank_candidates(results, self.experiment)[0], "development")
        for item in results:
            if item["trained_on"] == "persistent_activity":
                item["metrics"]["mae"] = 0.5
        self.assertEqual(rank_candidates(results, self.experiment)[0], "persistent_activity")

    def test_rejects_incomplete_duplicate_or_invalid_results(self) -> None:
        matrix = self.matrix()
        invalid_metric = deepcopy(matrix)
        invalid_metric[0]["metrics"]["brier"] = float("nan")
        for results in (matrix[:-1], matrix + [matrix[0]], invalid_metric):
            with self.assertRaises(ValueError):
                rank_candidates(results, self.experiment)
