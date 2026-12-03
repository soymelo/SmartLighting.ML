"""Confere geração coordenada, retomada e preservação dos arquivos existentes."""

import csv
import hashlib
import json
import unittest
from unittest.mock import patch

from experiment_fixtures import small_experiment
from smartlighting_ml.experiment import load_experiment
from smartlighting_ml.generate import write_dataset as generate_dataset
from smartlighting_ml.generate_experiment import generate_experiment, plan_generation
from smartlighting_ml.prepare import write_dataset as prepare_dataset


class GenerateExperimentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = small_experiment(generate_data=False)
        self.root, self.experiment, _ = self.fixture.__enter__()
        self.addCleanup(self.fixture.__exit__, None, None, None)
        self.report_path = self.root / plan_generation(self.experiment)["report_path"]

    def first_run(self):
        return generate_experiment(self.experiment, scenarios=["development"], seeds=[42])

    def test_plan_and_filters_do_not_write_files_or_accept_unknown_jobs(self) -> None:
        self.assertEqual(len(plan_generation(self.experiment)["jobs"]), 6)
        subset = plan_generation(self.experiment, scenarios=["development"], seeds=[43])
        self.assertEqual([(job["scenario_id"], job["seed"]) for job in subset["jobs"]], [("development", 43)])
        for options in ({"scenarios": ["holdout"]}, {"seeds": [99]}, {"seeds": [42, 42]},
                        {"scenarios": []}, {"seeds": [True]}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                plan_generation(self.experiment, **options)
        self.assertFalse((self.root / "data").exists())
        self.assertFalse(self.report_path.exists())

    def test_partial_generation_records_verified_counts_hashes_and_progress(self) -> None:
        messages = []
        report = generate_experiment(self.experiment, scenarios=["development"], seeds=[43], progress=messages.append)
        self.assertEqual(report["status"], "partial")
        self.assertEqual(report["expected_run_count"], 6)
        run = report["runs"][0]
        self.assertEqual(run["seed"], 43)
        self.assertEqual(run["status"], "complete")
        self.assertEqual(run["window_count"], 2304)
        self.assertEqual(run["example_count"], 2280)
        self.assertEqual(run["partition_examples"], {"training": 1128, "validation": 576, "final_test": 576})
        self.assertEqual(len(run["files_sha256"]), 5)
        for path, expected in run["files_sha256"].items():
            self.assertEqual(hashlib.sha256((self.root / path).read_bytes()).hexdigest(), expected)
        self.assertEqual(len(messages), 3)
        self.assertGreater(run["elapsed_seconds"], 0)
        self.assertEqual(json.loads(self.report_path.read_text(encoding="utf-8"))["status"], "partial")
        self.assertFalse((self.root / "models").exists())

    def test_resume_reuses_first_dataset_and_generates_only_five_remaining_jobs(self) -> None:
        first = self.first_run()["runs"][0]
        with patch("smartlighting_ml.generate_experiment.generate_dataset", wraps=generate_dataset) as generate:
            report = generate_experiment(self.experiment, resume=True)
        self.assertEqual(generate.call_count, 5)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(len(report["runs"]), 6)
        self.assertEqual(report["reused_runs"], [{"scenario_id": "development", "seed": 42}])
        self.assertEqual(report["runs"][0]["files_sha256"], first["files_sha256"])
        with patch("smartlighting_ml.generate_experiment.generate_dataset", side_effect=AssertionError("Não gerar novamente")):
            repeated = generate_experiment(self.experiment, resume=True)
        self.assertEqual(repeated["status"], "complete")
        self.assertEqual(len(repeated["runs"]), 6)

    def test_existing_report_and_orphan_destinations_are_not_overwritten(self) -> None:
        self.first_run()
        original = self.report_path.read_bytes()
        with self.assertRaisesRegex(ValueError, "--resume"):
            self.first_run()
        self.assertEqual(self.report_path.read_bytes(), original)
        with small_experiment(generate_data=False) as (root, experiment, _):
            plan = plan_generation(experiment)
            occupied = root / plan["jobs"][-1]["generated_dir"]
            occupied.mkdir(parents=True)
            (occupied / "keep.txt").write_text("preservar", encoding="utf-8")
            with patch("smartlighting_ml.generate_experiment.generate_dataset") as generate:
                with self.assertRaisesRegex(ValueError, "preservados"):
                    generate_experiment(experiment)
                generate.assert_not_called()
            self.assertEqual((occupied / "keep.txt").read_text(encoding="utf-8"), "preservar")
            self.assertFalse((root / plan["report_path"]).exists())

    def test_resume_rejects_changed_files_or_configuration(self) -> None:
        run = self.first_run()["runs"][0]
        path = self.root / run["processed_dir"] / "examples.csv"
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        report_before = self.report_path.read_bytes()
        with self.assertRaisesRegex(ValueError, "Arquivos alterados"):
            generate_experiment(self.experiment, resume=True)
        self.assertEqual(self.report_path.read_bytes(), report_before)
        path.write_bytes(original)
        config = self.root / "config/experiment.json"
        config.write_bytes(config.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "divergente"):
            generate_experiment(load_experiment(config), resume=True)

    def test_failure_preserves_partial_files_and_stops_following_jobs(self) -> None:
        with patch("smartlighting_ml.generate_experiment.prepare_dataset", side_effect=ValueError("falha simulada")):
            with self.assertRaisesRegex(RuntimeError, "etapa preparation"):
                generate_experiment(self.experiment)
        report = json.loads(self.report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "failed")
        self.assertEqual(len(report["runs"]), 1)
        run = report["runs"][0]
        self.assertEqual(run["stage"], "preparation")
        self.assertIn("falha simulada", run["error"])
        self.assertTrue((self.root / run["generated_dir"] / "sensor_events.csv").exists())
        with self.assertRaisesRegex(ValueError, "incompleta"):
            generate_experiment(self.experiment, resume=True)

    def test_verification_rejects_an_example_with_incorrect_history(self) -> None:
        def corrupt(scenario, generated, processed):
            result = prepare_dataset(scenario, generated, processed)
            path = processed / "examples.csv"
            with path.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                columns, rows = reader.fieldnames, list(reader)
            rows[0]["previous_30m_count"] = str(int(rows[0]["previous_30m_count"]) + 1)
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
            return result
        with patch("smartlighting_ml.generate_experiment.prepare_dataset", side_effect=corrupt):
            with self.assertRaisesRegex(RuntimeError, "etapa verification"):
                self.first_run()
        report = json.loads(self.report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["runs"][0]["status"], "failed")

    def test_zero_activity_keeps_all_empty_windows_and_examples(self) -> None:
        scenario_path = self.root / "scenarios/development.json"
        scenario = json.loads(scenario_path.read_text(encoding="utf-8"))
        for sensor in scenario["sensors"]:
            sensor["base_events_per_hour"] = 0
        scenario_path.write_text(json.dumps(scenario), encoding="utf-8")
        path = self.root / "config/experiment.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        config["frozen_inputs_sha256"]["scenarios/development.json"] = hashlib.sha256(scenario_path.read_bytes()).hexdigest()
        path.write_text(json.dumps(config), encoding="utf-8")
        report = generate_experiment(load_experiment(path), scenarios=["development"], seeds=[42])
        run = report["runs"][0]
        self.assertEqual(run["event_count"], 0)
        self.assertEqual(run["zero_window_count"], run["window_count"])
        self.assertEqual(run["example_count"], 2280)

    def test_same_configuration_and_seed_reproduce_all_five_data_files(self) -> None:
        first = self.first_run()["runs"][0]["files_sha256"]
        with small_experiment(generate_data=False) as (_, experiment, _):
            second = generate_experiment(experiment, scenarios=["development"], seeds=[42])
        self.assertEqual(first, second["runs"][0]["files_sha256"])
