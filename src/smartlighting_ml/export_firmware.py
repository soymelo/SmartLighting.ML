"""Congela pesos e exemplos para conferir a inferência integrada ao ESP32."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import date, timedelta
from pathlib import Path

from smartlighting_ml.dimming_policy import load_policy
from smartlighting_ml.compare_models import validate_selection_report
from smartlighting_ml.experiment import Experiment, frozen_input_path, load_experiment, validate_training_artifact
from smartlighting_ml.model import load_model
from smartlighting_ml.topology import load_topology


REFERENCE_INPUTS = (
    (3, 1, 0), (3, 1, 3), (18, 1, 0), (19, 1, 1),
    (19, 1, 6), (19, 5, 0), (19, 5, 6), (23, 6, 2),
)


def validate_export_inputs(
    model_path: Path, report_path: Path, policy_path: Path, experiment: Experiment,
    selection_report_path: Path | None, final_report_paths: tuple[Path, ...],
) -> dict:
    """Exige a semente definida, a seleção e testes dos mesmos pesos nos dois cenários."""
    source = model_path.read_bytes()
    model_hash = hashlib.sha256(source).hexdigest()
    artifact = json.loads(source)
    training_source = report_path.read_bytes()
    training_report = json.loads(training_source)
    validate_training_artifact(artifact, training_report, model_hash, experiment, phase="final_refit")
    model = load_model(model_path)
    if model.history_minutes != (30,) or len(model.weights) != 27:
        raise ValueError("O firmware exige exatamente 27 pesos e histórico de 30 minutos.")
    config = experiment.config
    if artifact["seed"] != config["selection"]["deployment_seed"]:
        raise ValueError("Exporte somente a semente de referência definida antes dos resultados.")
    if selection_report_path is None:
        raise ValueError("A exportação exige o relatório de seleção.")
    selection_source = selection_report_path.read_bytes()
    selection = json.loads(selection_source)
    selected = validate_selection_report(selection, experiment)
    selection_hash = hashlib.sha256(selection_source).hexdigest()
    if artifact["scenario_id"] != selected or artifact["selection_report_sha256"] != selection_hash:
        raise ValueError("Os pesos não correspondem ao candidato selecionado.")
    matching = [item for item in selection["datasets"]
                if item["scenario_id"] == selected and item["seed"] == artifact["seed"]]
    if len(matching) != 1 or any(matching[0].get(field) != artifact.get(field)
                               for field in ("input_metadata_sha256", "input_examples_sha256")):
        raise ValueError("A base dos pesos diverge da base usada na seleção.")
    configured_policy = frozen_input_path(experiment, "policy_path")
    policy_hash = hashlib.sha256(configured_policy.read_bytes()).hexdigest()
    if hashlib.sha256(policy_path.read_bytes()).hexdigest() != policy_hash:
        raise ValueError("A política informada diverge da política congelada.")
    topology_path = frozen_input_path(experiment, "topology_path")
    topology_hash = hashlib.sha256(topology_path.read_bytes()).hexdigest()
    topology = load_topology(topology_path)
    training_hash = hashlib.sha256(training_source).hexdigest()
    start = date.fromisoformat(config["generation"]["start_local"])
    expected = {
        "experiment_id": config["experiment_id"], "experiment_config_sha256": experiment.config_sha256,
        "source": "synthetic", "phase": "final_test", "model_phase": "final_refit",
        "model_file_sha256": model_hash, "training_report_sha256": training_hash,
        "selection_report_sha256": selection_hash, "policy_file_sha256": policy_hash,
        "topology_file_sha256": topology_hash, "seed": artifact["seed"],
        "model_training_scenario": selected, "model_training_days": experiment.final_refit_days,
        "test_start_local": (start + timedelta(days=experiment.final_refit_days)).isoformat(),
        "test_end_local_exclusive": (start + timedelta(days=config["generation"]["days"])).isoformat(),
    }
    final_reports = {}
    windows = config["temporal_split"]["final_test_days"] * 96
    for path in final_report_paths:
        content = path.read_bytes()
        report = json.loads(content)
        scenario = report.get("scenario_id")
        if scenario not in config["selection"]["evaluation_scenarios"] or scenario in final_reports:
            raise ValueError("Relatório final com cenário inesperado ou duplicado.")
        if (any(report.get(field) != value for field, value in expected.items())
                or report.get("final_test_used") is not True
                or report.get("final_test_used_for_selection") is not False
                or report.get("model_retrained_during_evaluation") is not False
                or report.get("policy_adjusted_during_evaluation") is not False):
            raise ValueError("O teste final não corresponde aos pesos, à política ou ao protocolo exportado.")
        matching = [item for item in selection["datasets"]
                    if item["scenario_id"] == scenario and item["seed"] == artifact["seed"]]
        if len(matching) != 1 or any(matching[0].get(field) != report.get(field)
                                   for field in ("input_metadata_sha256", "input_examples_sha256")):
            raise ValueError("A base avaliada no teste final diverge da seleção.")
        zone, luminaire = report.get("zone", {}), report.get("luminaire", {})
        metrics = zone.get("metrics", {})
        if (zone.get("window_count") != windows * len(topology.zone_ids)
                or luminaire.get("window_count") != windows * len(topology.luminaires)
                or any(type(metrics.get(name)) not in (int, float)
                       or not math.isfinite(metrics[name]) or metrics[name] < 0
                       for name in ("brier", "mae", "rmse"))):
            raise ValueError("O teste final não contém métricas ou cobertura completas.")
        final_reports[scenario] = {"scenario_id": scenario, "sha256": hashlib.sha256(content).hexdigest()}
    if set(final_reports) != set(config["selection"]["evaluation_scenarios"]):
        raise ValueError("A exportação exige os testes finais de todos os cenários previstos.")
    return {
        "experiment_id": config["experiment_id"], "experiment_config_sha256": experiment.config_sha256,
        "phase": artifact["phase"], "seed": artifact["seed"], "training_days": artifact["training_days"],
        "model_file_sha256": model_hash, "training_report_sha256": training_hash,
        "selection_report_sha256": selection_hash, "policy_file_sha256": policy_hash,
        "topology_file_sha256": topology_hash,
        "final_evaluation_reports": [final_reports[name] for name in sorted(final_reports)],
    }


def export_firmware(model_path: Path, report_path: Path, policy_path: Path,
                    model_output: Path, reference_output: Path, *, experiment: Experiment | None = None,
                    selection_report_path: Path | None = None, final_report_paths: tuple[Path, ...] = ()) -> None:
    """Confere a proveniência e registra previsões calculadas com os pesos exportados."""
    artifact = json.loads(model_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    model = load_model(model_path)
    policy = load_policy(policy_path)
    provenance = None
    if experiment is not None:
        provenance = validate_export_inputs(model_path, report_path, policy_path, experiment,
                                            selection_report_path, final_report_paths)
        inputs = [model_path, report_path, policy_path, selection_report_path, *final_report_paths]
        outputs = [model_output.resolve(), reference_output.resolve()]
        if (len(set(outputs)) != 2 or any(path.exists() for path in outputs)
                or set(outputs) & {path.resolve() for path in inputs if path is not None}):
            raise ValueError("Use saídas distintas e novas para preservar os pesos e relatórios existentes.")
    elif selection_report_path is not None or final_report_paths:
        raise ValueError("Informe --experiment para exportar o novo protocolo.")
    elif (artifact.get("scenario_id") != "persistent_activity"
            or artifact.get("scenario_id") != report.get("scenario_id")
            or artifact.get("scenario_sha256") != report.get("scenario_sha256")
            or artifact.get("training_days") != report.get("training_days")
            or artifact.get("training_days") != 28
            or report.get("model_scope") != "general_without_zone_identity"
            or report.get("final_test_used") is not False
            or report.get("holdout_used") is not False
            or model.history_minutes != (30,)):
        raise ValueError("Modelo escolhido e relatório de treino incompatíveis.")

    cases = []
    for hour, weekday, previous_count in REFERENCE_INPUTS:
        mean, probability = model.predict({
            "local_hour": hour,
            "local_weekday": weekday,
            "previous_30m_count": previous_count,
        })
        cases.append({
            "local_hour": hour,
            "local_weekday": weekday,
            "previous_30m_count": previous_count,
            "predicted_count": mean,
            "activity_probability": probability,
            "rest_pwm": policy.pwm_for_probability(probability),
        })
    reference = {
        "model_type": artifact["model_type"],
        "scenario_id": artifact["scenario_id"],
        "scenario_sha256": artifact["scenario_sha256"],
        "pwm_levels": {"low": policy.low_pwm, "standard": policy.standard_pwm,
                       "high": policy.high_pwm},
        "probability_thresholds": {"standard_at": policy.standard_at,
                                   "high_at": policy.high_at},
        "cases": cases,
    }
    if provenance is not None:
        reference["provenance"] = provenance
        # Preserva exatamente os bytes cujo hash foi registrado no teste final.
        model_output.parent.mkdir(parents=True, exist_ok=True)
        model_output.write_bytes(model_path.read_bytes())
        reference_output.parent.mkdir(parents=True, exist_ok=True)
        reference_output.write_text(json.dumps(reference, indent=2, ensure_ascii=False) + "\n",
                                     encoding="utf-8", newline="\n")
        return
    for path, contents in ((model_output, artifact), (reference_output, reference)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(contents, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--model-output", type=Path)
    parser.add_argument("--reference-output", type=Path)
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--selection-report", type=Path)
    parser.add_argument("--final-report", type=Path, action="append")
    args = parser.parse_args()
    experiment = load_experiment(args.experiment) if args.experiment else None
    if experiment is not None:
        if args.model is None or args.report is None:
            parser.error("Informe --model e --report dos pesos finais selecionados.")
        base = experiment.resolve_path(f"models/{experiment.config['output_namespace']}/firmware_export")
        model_output = args.model_output or base / "model.json"
        reference_output = args.reference_output or base / "reference.json"
    else:
        model_output = args.model_output or Path("config/firmware_model.json")
        reference_output = args.reference_output or Path("config/firmware_reference.json")
    policy = args.policy or (frozen_input_path(experiment, "policy_path") if experiment else Path("config/dimming_policy.json"))
    export_firmware(args.model or Path("models/persistent_activity/model.json"),
                    args.report or Path("models/persistent_activity/report.json"), policy,
                    model_output, reference_output, experiment=experiment,
                    selection_report_path=args.selection_report, final_report_paths=tuple(args.final_report or ()))
    print(f"Pesos escolhidos: {model_output}")
    print(f"Casos de referência: {reference_output}")


if __name__ == "__main__":
    main()
