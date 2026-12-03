import unittest
import csv
import json
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from experiment_fixtures import evaluation_models, small_experiment

from smartlighting_ml.dimming_policy import DimmingPolicy
from smartlighting_ml.evaluate_dimming import (
    compare_thresholds, write_experiment_validation_report, write_validation_report,
)
from smartlighting_ml.model import PoissonModel


class DimmingEvaluationTests(unittest.TestCase):
    def test_same_predictions_are_compared_across_thresholds(self) -> None:
        weights = [0.0] * 27
        weights[0] = -3.22
        weights[-1] = 1.0
        model = PoissonModel((30,), weights)
        start = datetime(2026, 8, 22, tzinfo=UTC)
        rows = [
            {
                "zone_id": "Z01", "prediction_at_utc": start + index * timedelta(minutes=15),
                "local_hour": 21, "local_weekday": 5,
                "previous_15m_count": 0, "previous_30m_count": recent,
                "previous_60m_count": recent, "next_15m_count": actual,
            }
            for index, (recent, actual) in enumerate(((0, 0), (1, 1), (3, 1), (7, 1)))
        ]
        policy = DimmingPolicy(10, 20, 50, 0.10, 0.25)
        records, summaries = compare_thresholds(rows, model, policy, (0.05, 0.10, 0.15), "example", -3)
        self.assertEqual(len(records), 12)
        self.assertEqual([summary["levels"]["low"]["windows"] for summary in summaries], [1, 2, 3])
        self.assertEqual([summary["levels"]["low"]["active"] for summary in summaries], [0, 1, 2])
        self.assertEqual(summaries[1]["levels"]["high"]["windows"], 1)
        self.assertEqual(summaries[1]["mean_rest_pwm_per_zone_window"], 22.5)
        self.assertEqual(summaries[1]["fixed_standard_pwm_per_zone_window"], 20)
        self.assertEqual(records[1]["observed_next_15m_count"], 1)
        self.assertEqual(records[0]["prediction_at_local"], "2026-08-21T21:00:00-03:00")

        changed_targets = [dict(row, next_15m_count=0) for row in rows]
        changed_records, _ = compare_thresholds(changed_targets, model, policy, (0.10,), "example", -3)
        self.assertEqual(
            [row["activity_probability"] for row in records[4:8]],
            [row["activity_probability"] for row in changed_records],
        )

    def test_rejects_invalid_thresholds(self) -> None:
        policy = DimmingPolicy(10, 20, 50, 0.10, 0.25)
        model = PoissonModel((30,), [0.0] * 27)
        row = {
            "zone_id": "Z01", "prediction_at_utc": datetime(2026, 8, 22, tzinfo=UTC),
            "local_hour": 21, "local_weekday": 5,
            "previous_15m_count": 0, "previous_30m_count": 0,
            "previous_60m_count": 0, "next_15m_count": 0,
        }
        for thresholds in ((0.25,), (0.10, 0.10), (0.0,)):
            with self.subTest(thresholds=thresholds), self.assertRaises(ValueError):
                compare_thresholds([row], model, policy, thresholds, "example", -3)


class ExperimentDimmingEvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = small_experiment()
        self.root, self.experiment, self.processed = self.fixture.__enter__()
        self.addCleanup(self.fixture.__exit__, None, None, None)
        _, self.candidate, self.final, self.scenario = evaluation_models(self.root, self.experiment, self.processed)
        self.input_dir = self.processed / self.scenario / "seed_42"
        self.output = self.root / "validation"

    def evaluate(self, input_dir=None, model_dir=None):
        model_dir = self.candidate if model_dir is None else model_dir
        return write_experiment_validation_report(
            input_dir or self.input_dir, model_dir / "model.json", model_dir / "report.json",
            self.output, self.experiment,
        )

    def test_validation_loads_frozen_candidate_and_uses_only_fixed_policy(self) -> None:
        model_path = self.candidate / "model.json"
        original = model_path.read_bytes()
        with patch("smartlighting_ml.evaluate_dimming.fit_poisson", side_effect=AssertionError("Não treinar")):
            with patch("smartlighting_ml.model.PoissonRegressor", side_effect=AssertionError("Não ajustar")):
                report = self.evaluate()
        self.assertEqual(report["phase"], "validation")
        self.assertEqual(report["model_phase"], "selection")
        self.assertFalse(report["final_test_used"])
        self.assertFalse(report["model_retrained_during_evaluation"])
        self.assertEqual(report["zone"]["window_count"], 576)
        self.assertEqual(report["luminaire"]["window_count"], 960)
        self.assertEqual(len(report["candidates"]), 1)
        self.assertEqual(report["probability_thresholds"], {"standard_at": 0.05, "high_at": 0.3})
        self.assertEqual(model_path.read_bytes(), original)
        with (self.output / "window_decisions.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(min(row["prediction_at_utc"] for row in rows), "2025-01-03T03:00:00Z")
        self.assertTrue(all(row["prediction_at_utc"] < "2025-01-04T03:00:00Z" for row in rows))

    def test_can_evaluate_the_same_candidate_on_the_other_scenario(self) -> None:
        other = next(s for s in self.experiment.scenarios if s != self.scenario)
        report = self.evaluate(self.processed / other / "seed_42")
        self.assertEqual(report["scenario_id"], other)
        self.assertEqual(report["model_training_scenario"], self.scenario)

    def test_rejects_final_weights_or_different_seed_in_validation(self) -> None:
        with self.assertRaisesRegex(ValueError, "fase"):
            self.evaluate(model_dir=self.final)
        with self.assertRaisesRegex(ValueError, "semente"):
            self.evaluate(self.processed / self.scenario / "seed_43")
        self.assertFalse(self.output.exists())

    def test_rejects_threshold_changes_and_tampered_candidate(self) -> None:
        policy_path = self.experiment.resolve_path(self.experiment.config["policy_path"])
        with self.assertRaisesRegex(ValueError, "limites fixos"):
            write_validation_report(self.input_dir, self.candidate / "report.json", policy_path,
                                    self.output, (0.1,), experiment=self.experiment,
                                    model_path=self.candidate / "model.json")
        path = self.candidate / "model.json"
        artifact = json.loads(path.read_text(encoding="utf-8"))
        artifact["weights"][0] += 1
        path.write_text(json.dumps(artifact), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "não correspondem"):
            self.evaluate()
        self.assertFalse(self.output.exists())

    def test_rejects_missing_first_validation_window_before_writing(self) -> None:
        other = next(s for s in self.experiment.scenarios if s != self.scenario)
        input_dir = self.processed / other / "seed_42"
        path = input_dir / "examples.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            rows = [row for row in reader if row["prediction_at_utc"] != "2025-01-03T03:00:00Z"]
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        metadata_path = input_dir / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["example_count"] = len(rows)
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "integralmente"):
            self.evaluate(input_dir)
        self.assertFalse(self.output.exists())
