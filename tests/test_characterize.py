"""Verifica estatísticas descritivas e exclusão do teste final."""

import csv
import hashlib
import json
import unittest

from experiment_fixtures import small_experiment
from smartlighting_ml.characterize import CountSummary, characterize_dataset, characterize_experiment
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
