"""Confere cobertura das comparações, agregação e critérios de escolha."""

import json
import unittest
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from experiment_fixtures import small_experiment
from smartlighting_ml.compare_models import (
    _cohort_identity, compare_experiment, plan_learning_curve, rank_candidates,
    validate_selection_report,
)
from smartlighting_ml.evaluate import calculate_metrics
from smartlighting_ml.generate_experiment import generate_experiment, plan_generation


class LearningCurvePlanTests(unittest.TestCase):
    def setUp(self) -> None:
        fixture = small_experiment(generate_data=False)
        self.root, self.experiment, _ = fixture.__enter__()
        self.addCleanup(fixture.__exit__, None, None, None)
        generate_experiment(self.experiment)
        namespace = self.experiment.config["output_namespace"]
        self.processed = self.root / "data/processed" / namespace

    def test_plan_uses_fixed_validation_without_fitting_or_scoring(self) -> None:
        with (patch("smartlighting_ml.compare_models.fit_poisson", side_effect=AssertionError("treinou")),
              patch("smartlighting_ml.compare_models.calculate_metrics", side_effect=AssertionError("avaliou"))):
            report = plan_learning_curve(self.processed, self.experiment)
        self.assertEqual(len(report["datasets"]), 6)
        self.assertEqual(len(report["cohorts"]), 12)
        self.assertEqual(report["planned_model_fits"], 12)
        self.assertEqual(report["planned_model_evaluations"], 24)
        self.assertEqual(report["planned_baseline_evaluations"], 36)
        self.assertFalse(report["model_training_performed"])
        self.assertFalse(report["model_selection_performed"])
        self.assertFalse(report["final_test_evaluated"])
        self.assertEqual({row["validation_examples"] for row in report["cohorts"]}, {576})
        self.assertEqual(len({row["validation_identity_sha256"] for row in report["cohorts"]}), 1)
        for row in report["cohorts"]:
            self.assertEqual(row["training_examples"], {1: 576, 2: 1128}[row["training_days"]])
            self.assertEqual(row["validation_start_local"], "2025-01-03T00:00:00-03:00")
            self.assertEqual(row["validation_end_local_exclusive"], "2025-01-04T00:00:00-03:00")
            self.assertEqual(row["final_test_examples_reserved"], 576)

    def test_plan_rejects_data_changed_since_generation(self) -> None:
        path = self.processed / "development/seed_42/examples.csv"
        with path.open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaisesRegex(ValueError, "Arquivo alterado"):
            plan_learning_curve(self.processed, self.experiment)

    def test_plan_requires_complete_generation(self) -> None:
        path = self.experiment.resolve_path(plan_generation(self.experiment)["report_path"])
        report = json.loads(path.read_text(encoding="utf-8"))
        report["runs"].pop()
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "todas as bases"):
            plan_learning_curve(self.processed, self.experiment)

    def test_identity_rejects_missing_or_duplicated_window(self) -> None:
        start = datetime(2025, 1, 1, tzinfo=UTC)
        end = start + timedelta(minutes=30)
        rows = [{"zone_id": "Z01", "prediction_at_utc": start + timedelta(minutes=15 * index)}
                for index in range(2)]
        self.assertEqual(_cohort_identity(rows, {"Z01"}, start, end)["examples"], 2)
        for invalid in (rows[:1], [rows[0], rows[0]]):
            with self.assertRaises(ValueError):
                _cohort_identity(invalid, {"Z01"}, start, end)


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
