"""Verifica o teste reservado e a ligação com pesos e seleção congelados."""

import csv
import json
import unittest
from datetime import UTC, datetime
from unittest.mock import patch

from experiment_fixtures import evaluation_models, small_experiment
from smartlighting_ml.evaluate import hour_zone_predictions
from smartlighting_ml.evaluate_final import evaluate_final
from smartlighting_ml.train import train_model


class FinalEvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = small_experiment()
        self.root, self.experiment, self.processed = self.fixture.__enter__()
        self.addCleanup(self.fixture.__exit__, None, None, None)
        self.selection, self.candidate, self.final, self.scenario = evaluation_models(
            self.root, self.experiment, self.processed,
        )
        self.input_dir = self.processed / self.scenario / "seed_42"
        self.output = self.root / "evaluation-final"

    def evaluate(self, input_dir=None, model_dir=None, output=None):
        model_dir = self.final if model_dir is None else model_dir
        return evaluate_final(input_dir or self.input_dir, model_dir / "model.json", model_dir / "report.json",
                              self.selection, output or self.output, self.experiment)

    def test_only_final_period_is_evaluated_and_baselines_use_past_without_fitting(self) -> None:
        original = (self.final / "model.json").read_bytes()
        cutoff = datetime(2025, 1, 4, 3, tzinfo=UTC)
        def baseline(past, future):
            self.assertTrue(all(row["prediction_at_utc"] < cutoff for row in past))
            self.assertTrue(all(row["prediction_at_utc"] >= cutoff for row in future))
            self.assertEqual(len(past), 1704)
            return hour_zone_predictions(past, future)
        with patch("smartlighting_ml.model.PoissonRegressor", side_effect=AssertionError("Não treinar no teste")):
            with patch("smartlighting_ml.evaluate_final.hour_zone_predictions", side_effect=baseline):
                report = self.evaluate()
        self.assertEqual(report["phase"], "final_test")
        self.assertEqual(report["model_phase"], "final_refit")
        self.assertEqual(report["test_start_local"], "2025-01-04")
        self.assertEqual(report["test_end_local_exclusive"], "2025-01-05")
        self.assertEqual(report["zone"]["window_count"], 576)
        self.assertEqual(report["luminaire"]["window_count"], 960)
        self.assertEqual(set(report["baseline_metrics"]), {"zero", "ultima_janela", "zona_hora"})
        self.assertEqual(report["baseline_metrics"]["zero"], report["zone"]["always_zero_baseline_metrics"])
        self.assertFalse(report["model_retrained_during_evaluation"])
        self.assertFalse(report["policy_adjusted_during_evaluation"])
        self.assertFalse(report["energy_measured"])
        self.assertEqual((self.final / "model.json").read_bytes(), original)
        with (self.output / "window_decisions.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertTrue(all("2025-01-04T03:00:00Z" <= row["prediction_at_utc"] < "2025-01-05T03:00:00Z" for row in rows))

    def test_rejects_selection_weights_and_wrong_seed(self) -> None:
        with self.assertRaisesRegex(ValueError, "fase"):
            self.evaluate(model_dir=self.candidate)
        with self.assertRaisesRegex(ValueError, "semente"):
            self.evaluate(self.processed / self.scenario / "seed_43")
        self.assertFalse(self.output.exists())

    def test_rejects_tampered_weights_or_unrelated_training_report(self) -> None:
        path = self.final / "model.json"
        original = path.read_bytes()
        artifact = json.loads(original)
        artifact["weights"][0] += 1
        path.write_text(json.dumps(artifact), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "não correspondem"):
            self.evaluate()
        path.write_bytes(original)
        report_path = self.final / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["experiment_config_sha256"] = "other"
        report_path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "não correspondem"):
            self.evaluate()
        self.assertFalse(self.output.exists())

    def test_rejects_selection_file_changed_since_refit(self) -> None:
        self.selection.write_bytes(self.selection.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "seleção informada"):
            self.evaluate()
        self.assertFalse(self.output.exists())

    def test_rechecks_frozen_policy_and_topology(self) -> None:
        for field in ("policy_path", "topology_path"):
            with self.subTest(field=field):
                path = self.experiment.resolve_path(self.experiment.config[field])
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                with self.assertRaisesRegex(ValueError, "congelada alterada"):
                    self.evaluate()
                self.assertFalse(self.output.exists())
                path.write_bytes(original)

    def test_rejects_dataset_changed_after_selection(self) -> None:
        path = self.input_dir / "metadata.json"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "divergem"):
            self.evaluate()
        self.assertFalse(self.output.exists())

    def test_does_not_overwrite_an_existing_final_evaluation(self) -> None:
        self.evaluate()
        original = (self.output / "final_report.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "preservar"):
            self.evaluate()
        self.assertEqual((self.output / "final_report.json").read_bytes(), original)

    def test_selected_model_is_evaluated_on_both_scenarios_for_all_seeds(self) -> None:
        count = 0
        for seed in (42, 43, 44):
            model_dir = self.final if seed == 42 else self.root / f"final_{seed}"
            if seed != 42:
                train_model(self.processed / self.scenario / f"seed_{seed}", model_dir,
                            experiment=self.experiment, stage="final-refit", selection_report_path=self.selection)
            for scenario in self.experiment.scenarios:
                report = self.evaluate(self.processed / scenario / f"seed_{seed}", model_dir,
                                       self.root / "all-final" / scenario / f"seed_{seed}")
                self.assertEqual(report["scenario_id"], scenario)
                self.assertEqual(report["seed"], seed)
                self.assertEqual(report["is_deployment_reference"], seed == 42)
                count += 1
        self.assertEqual(count, 6)
