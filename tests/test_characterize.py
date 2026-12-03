"""Verifica estatísticas descritivas e exclusão do teste final."""

import csv
import hashlib
import json
import unittest
from pathlib import Path

from experiment_fixtures import small_experiment
from smartlighting_ml.characterize import CountSummary, characterize_dataset, characterize_experiment, summarize_expansion
from smartlighting_ml.generate_experiment import generate_experiment, plan_generation


class CountSummaryTests(unittest.TestCase):
    def test_known_counts_have_population_variance_and_nearest_rank_quantiles(self) -> None:
        counter = CountSummary()
        for target in (0, 0, 1, 3):
            counter.add(target, target)
        result = counter.summary()
        self.assertEqual(result["window_count"], 4)
        self.assertEqual(result["activation_count"], 4)
        self.assertEqual(result["mean_count"], 1)
        self.assertEqual(result["population_variance"], 1.5)
        self.assertEqual(result["zero_window_rate"], 0.5)
        self.assertEqual(result["p50"], 0)
        self.assertEqual(result["p90"], 3)
        self.assertAlmostEqual(result["lag_15m_correlation"], 1)

    def test_empty_or_constant_groups_do_not_invent_a_correlation(self) -> None:
        counter = CountSummary()
        self.assertIsNone(counter.summary()["mean_count"])
        for _ in range(3):
            counter.add(0, 0)
        result = counter.summary()
        self.assertEqual(result["zero_window_rate"], 1)
        self.assertEqual(result["population_variance"], 0)
        self.assertIsNone(result["variance_to_mean"])
        self.assertIsNone(result["lag_15m_correlation"])


class CharacterizationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = small_experiment(generate_data=False)
        self.root, self.experiment, _ = self.fixture.__enter__()
        self.addCleanup(self.fixture.__exit__, None, None, None)
        self.generation = generate_experiment(self.experiment)
        self.plan = plan_generation(self.experiment)
        self.output = self.root / "characterization"

    def test_six_datasets_produce_exposure_normalized_profiles_without_training(self) -> None:
        config_path = self.root / "config/experiment.json"
        original = config_path.read_bytes()
        report = characterize_experiment(self.experiment, output_dir=self.output)
        self.assertEqual(len(report["runs"]), 6)
        self.assertEqual(report["analysis_partitions"], ["training", "validation"])
        self.assertFalse(report["final_test_analyzed"])
        self.assertEqual(report["runs"][0]["excluded_test_examples"], 576)
        self.assertEqual(report["runs"][0]["partitions"]["training"]["window_count"], 1128)
        self.assertEqual(report["runs"][0]["partitions"]["validation"]["window_count"], 576)
        self.assertEqual(len(report["tables_sha256"]), 8)
        for name, digest in report["tables_sha256"].items():
            self.assertEqual(hashlib.sha256((self.output / name).read_bytes()).hexdigest(), digest)
        with (self.output / "hourly_profile.csv").open(encoding="utf-8", newline="") as stream:
            hourly = list(csv.DictReader(stream))
        self.assertEqual(len(hourly), 6 * 2 * 24)
        with (self.output / "day_type_profile.csv").open(encoding="utf-8", newline="") as stream:
            weekend = [row for row in csv.DictReader(stream) if row["day_type"] == "weekend"]
        # Os dois dias de treino e o dia de validação da fixture são úteis;
        # o sábado está no teste reservado, não deve aparecer nestes perfis.
        self.assertTrue(all(row["window_count"] == "0" and row["mean_count"] == "" for row in weekend))
        self.assertEqual(config_path.read_bytes(), original)
        self.assertFalse((self.root / "models").exists())

    def test_final_targets_are_skipped_before_numeric_conversion(self) -> None:
        job = self.plan["jobs"][0]
        processed = self.root / job["processed_dir"]
        before, before_tables = characterize_dataset(processed, self.experiment)
        path = processed / "examples.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            columns, rows = reader.fieldnames, list(reader)
        for row in rows:
            if row["prediction_at_utc"] >= "2025-01-04T03:00:00Z":
                row["next_15m_count"] = "NAO_ANALISAR_TESTE"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        after, after_tables = characterize_dataset(processed, self.experiment)
        self.assertEqual(before["partitions"], after["partitions"])
        self.assertEqual(before_tables, after_tables)
        self.assertEqual(after["excluded_test_examples"], 576)

    def test_generation_must_be_complete_with_all_seeds(self) -> None:
        path = self.root / self.plan["report_path"]
        for changed in (self.generation | {"status": "partial"},
                        self.generation | {"runs": self.generation["runs"][:-1]}):
            with self.subTest(status=changed["status"]):
                path.write_text(json.dumps(changed), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "todas as bases"):
                    characterize_experiment(self.experiment, output_dir=self.output)
                self.assertFalse(self.output.exists())

    def test_modified_source_file_is_rejected_before_writing_analysis(self) -> None:
        path = self.root / self.plan["jobs"][0]["processed_dir"] / "examples.csv"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "Arquivo alterado"):
            characterize_experiment(self.experiment, output_dir=self.output)
        self.assertFalse(self.output.exists())

    def test_existing_analysis_is_not_overwritten(self) -> None:
        characterize_experiment(self.experiment, output_dir=self.output)
        original = (self.output / "dataset_characterization.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "preservar"):
            characterize_experiment(self.experiment, output_dir=self.output)
        self.assertEqual((self.output / "dataset_characterization.json").read_bytes(), original)

    def test_histograms_and_seed_summary_account_for_every_analyzed_window(self) -> None:
        report = characterize_experiment(self.experiment, output_dir=self.output)
        with (self.output / "count_distribution.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for run in report["runs"]:
            for partition in ("training", "validation"):
                selected = [row for row in rows if row["scenario_id"] == run["scenario_id"]
                            and int(row["seed"]) == run["seed"] and row["partition"] == partition]
                self.assertEqual(sum(int(row["window_count"]) for row in selected),
                                 run["partitions"][partition]["window_count"])
                self.assertAlmostEqual(sum(float(row["window_share"]) for row in selected), 1)
        self.assertTrue(all(row["seed_count"] == 3 for row in report["seed_summary"]
                            if row["metric"] == "mean_count"))


class ExpansionSummaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = small_experiment(generate_data=False)
        self.root, self.experiment, _ = self.fixture.__enter__()
        self.addCleanup(self.fixture.__exit__, None, None, None)
        generate_experiment(self.experiment)
        characterize_experiment(self.experiment)
        project = Path(__file__).resolve().parents[1]
        manifest_path = self.experiment.config["baseline_manifest"]
        target = self.root / manifest_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((project / manifest_path).read_bytes())
        manifest = json.loads(target.read_text(encoding="utf-8"))
        for item in manifest["preserved_files"]:
            path = self.root / item["snapshot"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((project / item["snapshot"]).read_bytes())
        self.output = self.root / "expansion"

    def test_volumes_separate_per_run_growth_from_additional_seeds(self) -> None:
        report = summarize_expansion(self.experiment, output_dir=self.output)
        self.assertEqual(report["totals"]["baseline_runs"], 2)
        self.assertEqual(report["totals"]["current_runs"], 6)
        self.assertEqual(report["totals"]["baseline_example_count"], 48336)
        self.assertEqual(report["totals"]["current_example_count"], 13680)
        self.assertEqual(len(report["per_run"]), 6)
        for row in report["per_run"]:
            self.assertEqual(row["baseline_days"], 42)
            self.assertEqual(row["current_days"], 4)
            self.assertEqual(row["baseline_example_count"], 24168)
            self.assertAlmostEqual(row["example_count_ratio"], 2280 / 24168)
        old = next(row for row in report["temporal_protocol"] if row["version"] == "baseline")
        new = next(row for row in report["temporal_protocol"] if row["version"] == "current")
        self.assertEqual(old["training_examples_per_run"], 12072)
        self.assertEqual(old["final_refit_examples_per_run"], 16104)
        self.assertEqual(new["final_refit_examples_per_run"], 1704)
        self.assertFalse(report["performance_gain_established"])
        self.assertFalse(report["model_training_performed"])
        self.assertFalse((self.root / "models").exists())
        for name, digest in report["tables_sha256"].items():
            self.assertEqual(hashlib.sha256((self.output / name).read_bytes()).hexdigest(), digest)

    def test_modified_historical_copy_is_rejected(self) -> None:
        path = self.root / "experiments/baseline_42_days/data/processed/development/metadata.json"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "Referência histórica alterada"):
            summarize_expansion(self.experiment, output_dir=self.output)
        self.assertFalse(self.output.exists())

    def test_incomplete_generation_or_modified_characterization_is_rejected(self) -> None:
        base = self.root / "experiments" / self.experiment.config["output_namespace"]
        path = base / "characterization/partition_summary.csv"
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "Tabela de caracterização alterada"):
            summarize_expansion(self.experiment, output_dir=self.output)
        path.write_bytes(original)
        generation = base / "generation_report.json"
        report = json.loads(generation.read_text(encoding="utf-8"))
        report["status"] = "partial"
        generation.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "incompatíveis ou incompletos"):
            summarize_expansion(self.experiment, output_dir=self.output)
        self.assertFalse(self.output.exists())

    def test_consolidation_preserves_source_reports_and_existing_summary(self) -> None:
        source = self.root / self.experiment.config["baseline_manifest"]
        original_source = source.read_bytes()
        summarize_expansion(self.experiment, output_dir=self.output)
        summary = self.output / "expansion_summary.json"
        original_summary = summary.read_bytes()
        with self.assertRaisesRegex(ValueError, "preservar"):
            summarize_expansion(self.experiment, output_dir=self.output)
        self.assertEqual(source.read_bytes(), original_source)
        self.assertEqual(summary.read_bytes(), original_summary)
