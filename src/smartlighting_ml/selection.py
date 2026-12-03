"""Confere a decisão congelada antes de permitir o reajuste final."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from smartlighting_ml.experiment import Experiment
from smartlighting_ml.model import PoissonModel


IMPLEMENTATION_FILES = ("model.py", "train.py", "evaluate.py", "compare_models.py",
                        "experiment.py", "dimming_policy.py", "selection.py")


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_frozen_selection(experiment: Experiment, selection_path: Path, selected: str,
                              input_dir: Path, context: dict) -> str:
    config = experiment.config
    manifest_path = experiment.resolve_path(f"experiments/{config['output_namespace']}/selection_manifest.json")
    if not manifest_path.is_file():
        raise ValueError("O reajuste final exige o manifesto de seleção congelado.")
    source = manifest_path.read_bytes()
    manifest = json.loads(source)
    if (manifest.get("schema_version") != 1 or manifest.get("status") != "frozen"
            or manifest.get("experiment_id") != config["experiment_id"]
            or manifest.get("final_test_used_for_selection") is not False):
        raise ValueError("Manifesto de seleção incompatível ou não congelado.")
    feature_order = PoissonModel(tuple(config["model"]["history_minutes"]), []).as_dict()["feature_order"]
    expected = {"training_scenario": selected, **config["model"],
                "feature_order": feature_order, "stored_weights": len(feature_order),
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
    if manifest.get("decision") != expected:
        raise ValueError("A decisão do manifesto diverge do protocolo ou candidato selecionado.")
    frozen = manifest.get("frozen_files_sha256", {})
    required = {selection_path.resolve().relative_to(experiment.project_root).as_posix(),
                *config["frozen_inputs_sha256"]}
    if not required.issubset(frozen) or experiment.config_sha256 not in frozen.values():
        raise ValueError("Manifesto sem identificação das entradas obrigatórias.")
    for relative, expected_hash in frozen.items():
        path = experiment.resolve_path(relative)
        if not path.is_relative_to(experiment.project_root) or not path.is_file() or _sha256(path) != expected_hash:
            raise ValueError(f"Entrada alterada após o congelamento: {relative}.")
    implementation = manifest.get("implementation", {}).get("files_sha256", {})
    if set(implementation) != {f"src/smartlighting_ml/{name}" for name in IMPLEMENTATION_FILES}:
        raise ValueError("Identificação da implementação congelada incompleta.")
    for name in IMPLEMENTATION_FILES:
        path = Path(__file__).with_name(name)
        digest = hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
        if digest != implementation[f"src/smartlighting_ml/{name}"]:
            raise ValueError(f"Implementação alterada após o congelamento: {name}.")
    datasets = manifest.get("datasets", [])
    identities = [(row["scenario_id"], row["seed"]) for row in datasets]
    required_ids = {(scenario, seed) for scenario in set(config["selection"]["candidate_training_scenarios"]
                                                       + config["selection"]["evaluation_scenarios"])
                    for seed in config["generation"]["seeds"]}
    if len(identities) != len(required_ids) or set(identities) != required_ids:
        raise ValueError("Bases do manifesto incompletas ou duplicadas.")
    matching = next(row for row in datasets if (row["scenario_id"], row["seed"]) == (context["scenario_id"], context["seed"]))
    expected_files = {(input_dir.resolve() / filename).relative_to(experiment.project_root).as_posix(): context[field]
                      for filename, field in (("metadata.json", "input_metadata_sha256"), ("examples.csv", "input_examples_sha256"))}
    if matching.get("files_sha256") != expected_files:
        raise ValueError("A base do reajuste diverge do manifesto congelado.")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    selected_contexts = {(item["scenario_id"], item["seed"]): item for item in selection["datasets"]}
    for row in datasets:
        original = selected_contexts[(row["scenario_id"], row["seed"])]
        expected_hashes = {"metadata.json": original["input_metadata_sha256"],
                           "examples.csv": original["input_examples_sha256"]}
        files = row["files_sha256"]
        if len(files) != 2 or {Path(name).name: value for name, value in files.items()} != expected_hashes:
            raise ValueError("Identificação de uma base incompleta ou divergente no manifesto.")
        for relative, expected_hash in files.items():
            path = experiment.resolve_path(relative)
            if not path.is_relative_to(experiment.project_root) or not path.is_file() or _sha256(path) != expected_hash:
                raise ValueError("Uma base foi alterada após o congelamento.")
    return hashlib.sha256(source).hexdigest()
