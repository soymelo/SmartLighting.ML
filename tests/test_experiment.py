"""Confere o protocolo e a identidade das bases sem executar treinamento."""

import hashlib
import json
import tempfile
import unittest
from copy import deepcopy
from datetime import date
from pathlib import Path

from smartlighting_ml.experiment import experiment_context, load_experiment, validate_dataset
from smartlighting_ml.generate import scenario_fingerprint, write_dataset as generate_dataset
from smartlighting_ml.prepare import write_dataset as prepare_dataset


ROOT = Path(__file__).resolve().parents[1]


class ExperimentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.config = json.loads((ROOT / "config/experiment_730_days.json").read_text(encoding="utf-8"))
        for relative_path in self.config["frozen_inputs_sha256"]:
            target = self.root / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / relative_path).read_bytes())
        self.path = self.root / "config/experiment.json"

    def load(self, config: dict | None = None):
        self.path.write_text(json.dumps(self.config if config is None else config), encoding="utf-8")
        return load_experiment(self.path)

    def metadata(self, experiment) -> dict:
        scenario = experiment.scenarios["development"]
        return {
            "source": "synthetic", "scenario_id": "development", "seed": 42,
            "start_local": "2025-01-01", "days": 730, "utc_offset_hours": -3,
            "window_minutes": 15, "scenario_sha256": scenario_fingerprint(scenario),
        }

    def test_loads_real_protocol_and_resolves_paths_against_project(self) -> None:
        experiment = self.load()
        self.assertEqual(experiment.training_days, 550)
        self.assertEqual(experiment.validation_days, 90)
        self.assertEqual(experiment.final_refit_days, 640)
        self.assertEqual(set(experiment.scenarios), {"development", "persistent_activity"})
        self.assertEqual(experiment.resolve_path("config/dimming_policy.json"), self.root / "config/dimming_policy.json")
        self.assertEqual(experiment.config_sha256, hashlib.sha256(self.path.read_bytes()).hexdigest())
        validate_dataset(self.metadata(experiment), experiment)
        context = experiment_context(self.metadata(experiment), experiment)
        self.assertEqual(context["seed"], 42)
        self.assertEqual(context["final_refit_days"], 640)
        self.assertEqual(context["experiment_config_sha256"], experiment.config_sha256)
        json.dumps(context)

    def test_rejects_invalid_configuration_before_running_experiment(self) -> None:
        cases = [
            ("generation", "days", True, "inteiro positivo"),
            ("generation", "start_local", "2025-02-30", "YYYY-MM-DD"),
            ("generation", "seeds", [42, 42], "sementes"),
            ("generation", "seeds", [True], "sementes"),
            ("temporal_split", "validation_days", 0, "soma dos períodos"),
            ("temporal_split", "final_test_days", 91, "soma dos períodos"),
            ("temporal_split", "method", "random", "divisão temporal"),
            ("learning_curve", "training_days", [551], "Curva"),
            ("learning_curve", "training_days", [21, 21], "Curva"),
            ("model", "include_zone_identity", True, "Poisson"),
            ("selection", "candidate_training_scenarios", ["unknown"], "cenário desconhecido"),
            ("selection", "deployment_seed", 99, "seleção"),
            ("selection", "candidate_training_days", 640, "seleção"),
            ("selection", "partition", "final_test", "seleção"),
            ("evaluation", "final_test_used_for_selection", True, "teste final"),
            ("evaluation", "baselines", ["unknown"], "referências"),
            ("evaluation", "forecast_metrics", ["accuracy"], "Métricas"),
        ]
        for section, field, value, message in cases:
            with self.subTest(section=section, field=field, value=value):
                changed = deepcopy(self.config)
                changed[section][field] = value
                with self.assertRaisesRegex(ValueError, message):
                    self.load(changed)

    def test_rejects_missing_sections_and_incompatible_schema(self) -> None:
        for section in ("generation", "temporal_split", "model", "selection", "evaluation"):
            with self.subTest(section=section):
                changed = deepcopy(self.config)
                del changed[section]
                with self.assertRaises(ValueError):
                    self.load(changed)
        changed = deepcopy(self.config)
        changed["schema_version"] = True
        with self.assertRaisesRegex(ValueError, "schema_version"):
            self.load(changed)

    def test_rejects_changed_or_missing_frozen_files(self) -> None:
        for relative_path in self.config["frozen_inputs_sha256"]:
            with self.subTest(path=relative_path):
                path = self.root / relative_path
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                with self.assertRaisesRegex(ValueError, "Hash divergente"):
                    self.load()
                path.unlink()
                with self.assertRaisesRegex(ValueError, "não encontrada"):
                    self.load()
                path.write_bytes(original)
        changed = deepcopy(self.config)
        del changed["frozen_inputs_sha256"]["config/dimming_policy.json"]
        with self.assertRaisesRegex(ValueError, "todos os cenários"):
            self.load(changed)

    def test_rejects_duplicate_scenario_ids_even_with_matching_file_hashes(self) -> None:
        path = self.root / "scenarios/persistent_activity.json"
        scenario = json.loads(path.read_text(encoding="utf-8"))
        scenario["scenario_id"] = "development"
        path.write_text(json.dumps(scenario), encoding="utf-8")
        self.config["frozen_inputs_sha256"]["scenarios/persistent_activity.json"] = hashlib.sha256(path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "scenario_id distintos"):
            self.load()

    def test_rejects_dataset_with_wrong_identity_or_period(self) -> None:
        experiment = self.load()
        cases = {
            "scenario_id": "holdout", "seed": 99, "days": 42,
            "start_local": "2026-08-01", "utc_offset_hours": 0,
            "window_minutes": 30, "source": "real", "scenario_sha256": "different",
        }
        for field, value in cases.items():
            with self.subTest(field=field):
                metadata = self.metadata(experiment)
                metadata[field] = value
                with self.assertRaises(ValueError):
                    validate_dataset(metadata, experiment)
        for seed in (None, True, 42.0):
            metadata = self.metadata(experiment)
            metadata["seed"] = seed
            with self.assertRaisesRegex(ValueError, "Semente"):
                validate_dataset(metadata, experiment)

    def test_small_generated_and_prepared_dataset_matches_protocol(self) -> None:
        self.config["generation"]["days"] = 4
        self.config["temporal_split"].update(initial_training_days=2, validation_days=1, final_test_days=1)
        self.config["learning_curve"]["training_days"] = [1, 2]
        self.config["selection"]["candidate_training_days"] = 2
        experiment = self.load()
        scenario = experiment.scenarios["development"]
        generated, processed = self.root / "generated", self.root / "processed"
        generate_dataset(scenario, date(2025, 1, 1), 4, 43, generated)
        prepare_dataset(scenario, generated, processed)
        metadata = json.loads((processed / "metadata.json").read_text(encoding="utf-8"))
        validate_dataset(metadata, experiment)
        self.assertEqual(metadata["seed"], 43)
        from smartlighting_ml.evaluate import load_examples, split_experiment
        metadata, examples = load_examples(processed)
        training, validation, test = split_experiment(examples, metadata, experiment)
        self.assertEqual([len(training), len(validation), len(test)], [1128, 576, 576])
