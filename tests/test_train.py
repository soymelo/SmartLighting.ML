"""Verifica os dados que chegam ao ajuste e a identidade dos pesos gerados."""

import hashlib
import json
import unittest
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from experiment_fixtures import small_experiment, write_selection_manifest
from smartlighting_ml.compare_models import compare_experiment
from smartlighting_ml.model import fit_poisson, load_model
from smartlighting_ml.train import train_model


class ExperimentTrainingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = small_experiment()
        self.root, self.experiment, self.processed = self.fixture.__enter__()
        self.addCleanup(self.fixture.__exit__, None, None, None)
        self.input_dir = self.processed / "development/seed_42"
        self.output = self.root / "models/selection"
        self.start = datetime(2025, 1, 1, 3, tzinfo=UTC)

    def selection_file(self):
        report = compare_experiment(self.processed, self.experiment)
        path = self.root / "selection.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        write_selection_manifest(self.root, self.experiment, self.processed, path)
        return report, path

    def test_selection_fits_only_initial_training_with_configured_parameters(self) -> None:
        with patch("smartlighting_ml.train.fit_poisson", wraps=fit_poisson) as fitting:
            report = train_model(self.input_dir, self.output, experiment=self.experiment)
        rows = fitting.call_args.args[0]
        self.assertEqual(fitting.call_count, 1)
        self.assertTrue(all(row["prediction_at_utc"] < self.start + timedelta(days=2) for row in rows))
        self.assertEqual(fitting.call_args.kwargs, self.experiment.config["model"]["regressor"])
        self.assertEqual(report["phase"], "selection")
        self.assertEqual(report["training_examples"], 1128)
        self.assertEqual(report["validation_examples"], 576)
        self.assertEqual(set(report["validation"]), {"brier", "mae", "rmse"})
        self.assertFalse(report["final_test_used"])
        self.assertEqual(report["model_file_sha256"], hashlib.sha256((self.output / "model.json").read_bytes()).hexdigest())
        self.assertEqual(load_model(self.output / "model.json").history_minutes, (30,))

    def test_final_refit_uses_train_and_validation_without_reassessing_them(self) -> None:
        selected, selection_path = self.selection_file()
        input_dir = self.processed / selected["selected_scenario"] / "seed_42"
        with patch("smartlighting_ml.train.fit_poisson", wraps=fit_poisson) as fitting:
            with patch("smartlighting_ml.train.calculate_metrics", side_effect=AssertionError("Não reavaliar validação")):
                report = train_model(input_dir, self.output, experiment=self.experiment,
                                     stage="final-refit", selection_report_path=selection_path)
        rows = fitting.call_args.args[0]
        self.assertEqual(fitting.call_count, 1)
        self.assertEqual(len(rows), 1704)
        self.assertTrue(all(row["prediction_at_utc"] < self.start + timedelta(days=3) for row in rows))
        self.assertTrue(any(row["prediction_at_utc"] >= self.start + timedelta(days=2) for row in rows))
        self.assertEqual(report["phase"], "final_refit")
        self.assertEqual(report["training_days"], 3)
        self.assertIsNone(report["validation"])
        self.assertFalse(report["final_test_used"])
        self.assertEqual(report["selection_report_sha256"], hashlib.sha256(selection_path.read_bytes()).hexdigest())
        manifest = self.root / f"experiments/{self.experiment.config['output_namespace']}/selection_manifest.json"
        self.assertEqual(report["selection_manifest_sha256"], hashlib.sha256(manifest.read_bytes()).hexdigest())

    def test_final_refit_requires_unchanged_manifest_before_fitting(self) -> None:
        from copy import deepcopy
        selected, selection_path = self.selection_file()
        input_dir = self.processed / selected["selected_scenario"] / "seed_42"
        manifest = self.root / f"experiments/{self.experiment.config['output_namespace']}/selection_manifest.json"
        original = json.loads(manifest.read_text(encoding="utf-8"))
        changes = []
        for field, value in (("history_minutes", [60]), ("deployment_seed", 44),
                             ("training_scenario", "unknown")):
            altered = deepcopy(original)
            altered["decision"][field] = value
            changes.append(altered)
        altered = deepcopy(original)
        altered["implementation"]["files_sha256"]["src/smartlighting_ml/model.py"] = "0" * 64
        changes.append(altered)
        altered = deepcopy(original)
        altered["frozen_files_sha256"][selection_path.relative_to(self.root).as_posix()] = "0" * 64
        changes.append(altered)
        altered = deepcopy(original)
        altered["datasets"].pop()
        changes.append(altered)
        altered = deepcopy(original)
        altered["datasets"][0]["files_sha256"] = {}
        changes.append(altered)
        for altered in changes:
            manifest.write_text(json.dumps(altered), encoding="utf-8")
            with patch("smartlighting_ml.train.fit_poisson") as fitting:
                with self.assertRaises(ValueError):
                    train_model(input_dir, self.output, experiment=self.experiment,
                                stage="final-refit", selection_report_path=selection_path)
                fitting.assert_not_called()
            self.assertFalse(self.output.exists())
        manifest.unlink()
        with patch("smartlighting_ml.train.fit_poisson") as fitting:
            with self.assertRaisesRegex(ValueError, "exige o manifesto"):
                train_model(input_dir, self.output, experiment=self.experiment,
                            stage="final-refit", selection_report_path=selection_path)
            fitting.assert_not_called()

    def test_rejects_final_refit_without_selection_or_from_other_scenario(self) -> None:
        with patch("smartlighting_ml.train.fit_poisson") as fitting:
            with self.assertRaisesRegex(ValueError, "exige o relatório"):
                train_model(self.input_dir, self.output, experiment=self.experiment, stage="final-refit")
            fitting.assert_not_called()
        report, path = self.selection_file()
        other = next(name for name in self.experiment.scenarios if name != report["selected_scenario"])
        with self.assertRaisesRegex(ValueError, "candidato escolhido"):
            train_model(self.processed / other / "seed_42", self.output, experiment=self.experiment,
                        stage="final-refit", selection_report_path=path)
        self.assertFalse(self.output.exists())

    def test_rejects_tampered_incomplete_or_foreign_selection_before_fitting(self) -> None:
        original, path = self.selection_file()
        input_dir = self.processed / original["selected_scenario"] / "seed_42"
        changes = [
            {"experiment_config_sha256": "different"}, {"final_test_used": True},
            {"results": original["results"][:-1]},
            {"selected_scenario": "unknown"}, {"deployment_seed": 44},
        ]
        for changed in changes:
            with self.subTest(change=list(changed)):
                path.write_text(json.dumps(original | changed), encoding="utf-8")
                with patch("smartlighting_ml.train.fit_poisson") as fitting:
                    with self.assertRaises(ValueError):
                        train_model(input_dir, self.output, experiment=self.experiment,
                                    stage="final-refit", selection_report_path=path)
                    fitting.assert_not_called()

    def test_rejects_changed_dataset_after_selection(self) -> None:
        report, path = self.selection_file()
        input_dir = self.processed / report["selected_scenario"] / "seed_42"
        metadata_path = input_dir / "metadata.json"
        metadata_path.write_bytes(metadata_path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "arquivos usados na seleção"):
            train_model(input_dir, self.output, experiment=self.experiment,
                        stage="final-refit", selection_report_path=path)

    def test_does_not_overwrite_existing_stage_or_accept_invalid_stage(self) -> None:
        report = train_model(self.input_dir, self.output, experiment=self.experiment)
        original = (self.output / "model.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "diretório de saída"):
            train_model(self.input_dir, self.output, experiment=self.experiment)
        self.assertEqual((self.output / "model.json").read_bytes(), original)
        self.assertEqual(report["phase"], "selection")
        with self.assertRaisesRegex(ValueError, "Etapa inválida"):
            train_model(self.input_dir, self.root / "unused", experiment=self.experiment, stage="test")

    def test_final_test_targets_do_not_change_selection_weights_or_metrics(self) -> None:
        import csv
        first = train_model(self.input_dir, self.output, experiment=self.experiment)
        path = self.input_dir / "examples.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        for row in rows:
            if datetime.fromisoformat(row["prediction_at_utc"]) >= self.start + timedelta(days=3):
                row["next_15m_count"] = "1000"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        second_output = self.root / "models/other-selection"
        second = train_model(self.input_dir, second_output, experiment=self.experiment)
        self.assertEqual(load_model(self.output / "model.json").weights,
                         load_model(second_output / "model.json").weights)
        self.assertEqual(first["validation"], second["validation"])
        self.assertNotEqual(first["input_examples_sha256"], second["input_examples_sha256"])
