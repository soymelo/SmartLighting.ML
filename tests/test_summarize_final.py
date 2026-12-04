"""Confere a agregação por semente e a identificação dos resultados finais."""

import unittest
from copy import deepcopy

from experiment_fixtures import small_experiment
from smartlighting_ml.summarize_final import consolidate_final, summarize_final


class FinalSummaryTests(unittest.TestCase):
    def setUp(self):
        fixture = small_experiment(generate_data=False)
        self.root, self.experiment, _ = fixture.__enter__()
        self.addCleanup(fixture.__exit__, None, None, None)
        self.hashes = {seed: f"{seed:064x}" for seed in (42, 43, 44)}
        self.reports = []
        for scenario_index, scenario in enumerate(("development", "persistent_activity")):
            for seed_index, seed in enumerate((42, 43, 44)):
                brier = (seed_index + 1) * 0.1 + scenario_index * 0.02
                metrics = {"brier": brier, "mae": brier * 2, "rmse": brier * 3}
                self.reports.append({
                    "scenario_id": scenario, "seed": seed,
                    "experiment_id": self.experiment.config["experiment_id"],
                    "experiment_config_sha256": self.experiment.config_sha256,
                    "phase": "final_test", "model_phase": "final_refit",
                    "model_training_scenario": "persistent_activity", "model_training_days": 3,
                    "model_file_sha256": self.hashes[seed],
                    "test_start_local": "2025-01-04", "test_end_local_exclusive": "2025-01-05",
                    "zone": {"window_count": 576, "metrics": metrics},
                    "baseline_metrics": {name: dict(metrics) for name in ("zero", "ultima_janela", "zona_hora")},
                    "final_test_used": True, "final_test_used_for_selection": False,
                    "model_retrained_during_evaluation": False, "policy_adjusted_during_evaluation": False,
                    "is_deployment_reference": seed == 42,
                })

    def test_uses_seed_means_for_deviation_and_preserves_deployment_seed(self):
        rows = consolidate_final(self.reports, self.experiment, "persistent_activity", self.hashes)
        self.assertEqual(len(rows), 12)
        combined = next(row for row in rows if row["evaluated_on"] == "all" and row["method"] == "poisson")
        self.assertAlmostEqual(combined["brier_mean"], 0.21)
        self.assertAlmostEqual(combined["brier_sample_std"], 0.1)
        self.assertAlmostEqual(combined["brier_deployment_seed"], 0.11)
        self.assertEqual(combined["deployment_seed"], 42)
        self.assertEqual(combined["seeds"], 3)
        regular = next(row for row in rows if row["evaluated_on"] == "development" and row["method"] == "poisson")
        self.assertAlmostEqual(regular["brier_mean"], 0.2)
        self.assertAlmostEqual(regular["brier_deployment_seed"], 0.1)

    def test_rejects_missing_or_duplicate_evaluations(self):
        for reports in (self.reports[:-1], self.reports + [self.reports[0]]):
            with self.assertRaisesRegex(ValueError, "incompletos, duplicados"):
                consolidate_final(reports, self.experiment, "persistent_activity", self.hashes)

    def test_rejects_wrong_period_weights_phase_or_invalid_metrics(self):
        for key, value in (("test_start_local", "2025-01-03"), ("model_file_sha256", "wrong"),
                           ("phase", "selection"), ("model_retrained_during_evaluation", True),
                           ("is_deployment_reference", False), ("model_training_scenario", "development")):
            reports = deepcopy(self.reports)
            reports[0][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                consolidate_final(reports, self.experiment, "persistent_activity", self.hashes)
        for method in ("poisson", "zona_hora"):
            reports = deepcopy(self.reports)
            metrics = reports[0]["zone"]["metrics"] if method == "poisson" else reports[0]["baseline_metrics"][method]
            metrics["brier"] = float("nan")
            with self.assertRaisesRegex(ValueError, "Métrica final inválida"):
                consolidate_final(reports, self.experiment, "persistent_activity", self.hashes)

    def test_does_not_overwrite_existing_summary(self):
        output = self.root / "summary"
        output.mkdir()
        marker = output / "existing.txt"
        marker.write_text("preservado", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "já existe"):
            summarize_final(self.experiment, output)
        self.assertEqual(marker.read_text(encoding="utf-8"), "preservado")
