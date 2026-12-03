"""Confere a exportação dos pesos efetivamente selecionados e avaliados."""

import hashlib
import json
import unittest

from experiment_fixtures import evaluated_models, small_experiment
from smartlighting_ml.export_cpp_weights import export_cpp_weights, render_header
from smartlighting_ml.export_firmware import export_firmware
from smartlighting_ml.model import load_model
from smartlighting_ml.train import train_model


class ExperimentExportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = small_experiment()
        self.root, self.experiment, self.processed = self.fixture.__enter__()
        self.addCleanup(self.fixture.__exit__, None, None, None)
        self.selection, self.candidate, self.final, self.scenario, self.reports = evaluated_models(
            self.root, self.experiment, self.processed,
        )
        self.policy = self.experiment.resolve_path(self.experiment.config["policy_path"])
        self.output = self.root / "export/model.json"
        self.reference = self.root / "export/reference.json"

    def export(self, *, reports=None, model_dir=None, selection=None):
        model_dir = self.final if model_dir is None else model_dir
        export_firmware(model_dir / "model.json", model_dir / "report.json", self.policy,
                        self.output, self.reference, experiment=self.experiment,
                        selection_report_path=selection or self.selection,
                        final_report_paths=self.reports if reports is None else reports)

    def header_kwargs(self):
        return {"experiment": self.experiment, "report_path": self.final / "report.json",
                "selection_report_path": self.selection, "final_report_paths": self.reports}

    def test_json_keeps_the_exact_evaluated_bytes_and_reference_predictions(self) -> None:
        source = (self.final / "model.json").read_bytes()
        self.export()
        self.assertEqual(self.output.read_bytes(), source)
        self.assertEqual((self.final / "model.json").read_bytes(), source)
        reference = json.loads(self.reference.read_text(encoding="utf-8"))
        self.assertEqual(reference["scenario_id"], self.scenario)
        self.assertEqual(reference["provenance"]["seed"], 42)
        self.assertEqual(reference["provenance"]["training_days"], 3)
        self.assertEqual(reference["provenance"]["model_file_sha256"], hashlib.sha256(source).hexdigest())
        self.assertEqual({item["scenario_id"] for item in reference["provenance"]["final_evaluation_reports"]},
                         {"development", "persistent_activity"})
        model = load_model(self.output)
        self.assertEqual(len(reference["cases"]), 8)
        for case in reference["cases"]:
            count, probability = model.predict(case)
            self.assertEqual(count, case["predicted_count"])
            self.assertEqual(probability, case["activity_probability"])
            self.assertEqual(case["rest_pwm"], 40 if probability >= 0.3 else 20 if probability >= 0.05 else 10)

    def test_header_preserves_weights_indices_policy_and_provenance(self) -> None:
        self.export()
        header = render_header(self.output, self.policy, **self.header_kwargs())
        self.assertEqual(header, render_header(self.output, self.policy, **self.header_kwargs()))
        weights = [float(line.strip().split(",", 1)[0]) for line in header.splitlines() if line.startswith("    ")]
        self.assertEqual(weights, load_model(self.output).weights)
        for text in ("WeightCount = 27", "Previous30mIndex = 26", "StandardAt = 0.05", "HighAt = 0.3",
                     "LowPwm = 10", "StandardPwm = 20", "HighPwm = 40",
                     f"({self.scenario}, 3 dias)", "semente: 42", "SHA-256 do teste development",
                     "SHA-256 do teste persistent_activity"):
            self.assertIn(text, header)
        path = self.root / "cpp/ActivityModelWeights.h"
        export_cpp_weights(self.output, self.policy, path, **self.header_kwargs())
        self.assertEqual(path.read_text(encoding="utf-8"), header)
        with self.assertRaisesRegex(ValueError, "já existe"):
            export_cpp_weights(self.output, self.policy, path, **self.header_kwargs())

    def test_missing_or_duplicate_final_reports_do_not_create_export_files(self) -> None:
        for reports in ((), self.reports[:1], (self.reports[0], self.reports[0])):
            with self.subTest(count=len(reports)):
                with self.assertRaises(ValueError):
                    self.export(reports=reports)
                self.assertFalse(self.output.exists())

    def test_final_report_must_match_model_policy_and_complete_test_period(self) -> None:
        original = json.loads(self.reports[0].read_text(encoding="utf-8"))
        for changed in ({"model_file_sha256": "other"}, {"policy_file_sha256": "other"},
                        {"final_test_used_for_selection": True},
                        {"zone": original["zone"] | {"window_count": 1}}):
            with self.subTest(change=list(changed)):
                path = self.root / "changed-final-report.json"
                path.write_text(json.dumps(original | changed), encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.export(reports=(path, self.reports[1]))
                self.assertFalse(self.output.exists())

    def test_rejects_selection_weights_and_nonreference_seed(self) -> None:
        with self.assertRaisesRegex(ValueError, "fase"):
            self.export(model_dir=self.candidate)
        other = self.root / "final-seed-43"
        train_model(self.processed / self.scenario / "seed_43", other, experiment=self.experiment,
                    stage="final-refit", selection_report_path=self.selection)
        with self.assertRaisesRegex(ValueError, "semente de referência"):
            self.export(model_dir=other)
        self.assertFalse(self.output.exists())

    def test_changed_selection_and_weights_are_rejected(self) -> None:
        path = self.root / "other-selection.json"
        path.write_bytes(self.selection.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "candidato selecionado"):
            self.export(selection=path)
        model_path = self.final / "model.json"
        artifact = json.loads(model_path.read_text(encoding="utf-8"))
        artifact["weights"][0] += 1
        model_path.write_text(json.dumps(artifact), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "não correspondem"):
            self.export()

    def test_cannot_overwrite_export_or_generate_header_without_provenance(self) -> None:
        self.export()
        original = self.output.read_bytes()
        with self.assertRaisesRegex(ValueError, "saídas distintas e novas"):
            self.export()
        self.assertEqual(self.output.read_bytes(), original)
        with self.assertRaisesRegex(ValueError, "relatório de treinamento"):
            render_header(self.output, self.policy, experiment=self.experiment)


class AlternativeSelectedScenarioTests(unittest.TestCase):
    def test_export_also_accepts_persistent_activity_when_selected(self) -> None:
        with small_experiment(candidate_scenarios=("persistent_activity",)) as (root, experiment, processed):
            selection, _, final, scenario, reports = evaluated_models(root, experiment, processed)
            policy = experiment.resolve_path(experiment.config["policy_path"])
            output, reference = root / "export/model.json", root / "export/reference.json"
            export_firmware(final / "model.json", final / "report.json", policy, output, reference,
                            experiment=experiment, selection_report_path=selection, final_report_paths=reports)
            self.assertEqual(scenario, "persistent_activity")
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["scenario_id"], "persistent_activity")
            header = render_header(output, policy, experiment=experiment, report_path=final / "report.json",
                                   selection_report_path=selection, final_report_paths=reports)
            self.assertIn("persistent_activity, 3 dias", header)
