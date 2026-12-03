"""Bases temporárias pequenas para testar o protocolo sem gerar os 730 dias."""

import json
import hashlib
import tempfile
from contextlib import contextmanager
from datetime import date
from pathlib import Path

from smartlighting_ml.experiment import load_experiment
from smartlighting_ml.generate import write_dataset as generate_dataset
from smartlighting_ml.prepare import write_dataset as prepare_dataset


ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def small_experiment(*, candidate_scenarios=None, generate_data=True):
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        root = Path(directory)
        config = json.loads((ROOT / "config/experiment_730_days.json").read_text(encoding="utf-8"))
        for relative_path in config["frozen_inputs_sha256"]:
            target = root / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / relative_path).read_bytes())
        config["experiment_id"] = "test_small_protocol"
        config["generation"]["days"] = 4
        config["temporal_split"].update(initial_training_days=2, validation_days=1, final_test_days=1)
        config["selection"]["candidate_training_days"] = 2
        if candidate_scenarios is not None:
            config["selection"]["candidate_training_scenarios"] = list(candidate_scenarios)
        config["learning_curve"]["training_days"] = [1, 2]
        path = root / "config/experiment.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        experiment = load_experiment(path)
        processed = root / "processed"
        if generate_data:
            for scenario_id, scenario in experiment.scenarios.items():
                for seed in config["generation"]["seeds"]:
                    generated = root / "generated" / scenario_id / f"seed_{seed}"
                    output = processed / scenario_id / f"seed_{seed}"
                    generate_dataset(scenario, date(2025, 1, 1), 4, seed, generated)
                    prepare_dataset(scenario, generated, output)
        yield root, experiment, processed


def write_selection_manifest(root, experiment, processed, selection_path):
    """Produz um manifesto pequeno coerente com a seleção temporária do teste."""
    from smartlighting_ml.model import PoissonModel
    from smartlighting_ml.selection import IMPLEMENTATION_FILES
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    config = experiment.config
    features = PoissonModel(tuple(config["model"]["history_minutes"]), []).as_dict()["feature_order"]
    decision = {"training_scenario": selection["selected_scenario"], **config["model"],
                "feature_order": features, "stored_weights": len(features),
                "primary_selection_metric": config["selection"]["primary_metric"],
                "selection_aggregation": config["selection"]["aggregation"],
                "temporal_protocol": {"method": config["temporal_split"]["method"],
                                      "initial_training_days": experiment.training_days,
                                      "validation_days": experiment.validation_days,
                                      "final_refit_days": experiment.final_refit_days,
                                      "final_test_days": config["temporal_split"]["final_test_days"],
                                      "past_history_across_boundaries": config["temporal_split"]["past_history_across_boundaries"]},
                "evaluation_scenarios": config["selection"]["evaluation_scenarios"],
                "seeds": config["generation"]["seeds"], "deployment_seed": config["selection"]["deployment_seed"],
                "seed_selected_by_score": config["selection"]["select_seed_by_score"],
                "metrics": config["evaluation"]["forecast_metrics"], "baselines": config["evaluation"]["baselines"],
                "rest_policy": json.loads(experiment.resolve_path(config["policy_path"]).read_text(encoding="utf-8"))}
    sources = [root / "config/experiment.json", selection_path,
               *[experiment.resolve_path(name) for name in config["frozen_inputs_sha256"]]]
    datasets = [{"scenario_id": row["scenario_id"], "seed": row["seed"],
                 "files_sha256": {(processed / row["scenario_id"] / f"seed_{row['seed']}" / name).relative_to(root).as_posix(): row[field]
                                  for name, field in (("metadata.json", "input_metadata_sha256"), ("examples.csv", "input_examples_sha256"))}}
                for row in selection["datasets"]]
    manifest = {"schema_version": 1, "status": "frozen", "experiment_id": config["experiment_id"],
                "final_test_used_for_selection": False, "decision": decision, "datasets": datasets,
                "frozen_files_sha256": {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
                "implementation": {"files_sha256": {f"src/smartlighting_ml/{name}": hashlib.sha256(
                    (ROOT / "src/smartlighting_ml" / name).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
                    for name in IMPLEMENTATION_FILES}}}
    path = root / f"experiments/{config['output_namespace']}/selection_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def evaluation_models(root, experiment, processed):
    """Produz candidatos e pesos finais de teste com a seleção correspondente."""
    from smartlighting_ml.compare_models import compare_experiment
    from smartlighting_ml.train import train_model
    selection = compare_experiment(processed, experiment)
    selection_path = root / "selection.json"
    selection_path.write_text(json.dumps(selection), encoding="utf-8")
    write_selection_manifest(root, experiment, processed, selection_path)
    scenario = selection["selected_scenario"]
    input_dir = processed / scenario / "seed_42"
    candidate_dir, final_dir = root / "candidate", root / "final"
    train_model(input_dir, candidate_dir, experiment=experiment)
    train_model(input_dir, final_dir, experiment=experiment, stage="final-refit",
                selection_report_path=selection_path)
    return selection_path, candidate_dir, final_dir, scenario


def evaluated_models(root, experiment, processed):
    """Inclui os dois relatórios finais exigidos para exportar a semente 42."""
    from smartlighting_ml.evaluate_final import evaluate_final
    selection, candidate, final, scenario = evaluation_models(root, experiment, processed)
    reports = []
    for evaluation_scenario in experiment.config["selection"]["evaluation_scenarios"]:
        output = root / "final-evaluations" / evaluation_scenario
        evaluate_final(processed / evaluation_scenario / "seed_42", final / "model.json", final / "report.json",
                       selection, output, experiment)
        reports.append(output / "final_report.json")
    return selection, candidate, final, scenario, tuple(reports)
