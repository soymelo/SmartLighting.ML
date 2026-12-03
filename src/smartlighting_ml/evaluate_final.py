"""Avalia o período final reservado usando pesos reajustados e política congelada."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, date, datetime, time, timedelta, timezone
from pathlib import Path

from smartlighting_ml.compare_models import validate_selection_report
from smartlighting_ml.dimming_policy import load_policy
from smartlighting_ml.evaluate import calculate_metrics, hour_zone_predictions, load_examples, split_experiment
from smartlighting_ml.evaluate_holdout import evaluate_frozen_model
from smartlighting_ml.experiment import (
    Experiment, dataset_context, frozen_input_path, load_experiment, validate_training_artifact,
)
from smartlighting_ml.model import load_model
from smartlighting_ml.topology import load_topology


def evaluate_final(
    input_dir: Path, model_path: Path, training_report_path: Path,
    selection_report_path: Path, output_dir: Path, experiment: Experiment,
) -> dict:
    """Não ajusta modelo nem limites; as referências usam somente o passado do teste."""
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError("O diretório do teste final deve estar vazio para preservar os resultados.")
    source = model_path.read_bytes()
    artifact = json.loads(source)
    training_report = json.loads(training_report_path.read_text(encoding="utf-8"))
    model_hash = hashlib.sha256(source).hexdigest()
    validate_training_artifact(artifact, training_report, model_hash, experiment, phase="final_refit")
    selection_source = selection_report_path.read_bytes()
    selection = json.loads(selection_source)
    selected = validate_selection_report(selection, experiment)
    selection_hash = hashlib.sha256(selection_source).hexdigest()
    if artifact["scenario_id"] != selected or artifact["selection_report_sha256"] != selection_hash:
        raise ValueError("O modelo final não corresponde à seleção informada.")
    model = load_model(model_path)
    metadata, examples = load_examples(input_dir)
    training, validation, final_test = split_experiment(examples, metadata, experiment)
    context = dataset_context(input_dir, metadata, experiment)
    if (metadata["seed"] != artifact["seed"]
            or metadata["scenario_id"] not in experiment.config["selection"]["evaluation_scenarios"]):
        raise ValueError("Cenário ou semente do teste incompatível com o modelo final.")
    for identity, scenario_id in ((artifact, artifact["scenario_id"]), (context, metadata["scenario_id"])):
        matched = [item for item in selection["datasets"]
                   if item["scenario_id"] == scenario_id and item["seed"] == metadata["seed"]]
        if len(matched) != 1 or any(matched[0].get(field) != identity.get(field)
                                   for field in ("input_metadata_sha256", "input_examples_sha256")):
            raise ValueError("Os arquivos de treinamento ou teste divergem dos identificados na seleção.")
    policy_path = frozen_input_path(experiment, "policy_path")
    topology_path = frozen_input_path(experiment, "topology_path")
    baselines = {
        "zero": [(0.0, 0.0)] * len(final_test),
        "ultima_janela": [(float(row["previous_15m_count"]), float(row["previous_15m_count"] > 0))
                          for row in final_test],
        "zona_hora": hour_zone_predictions(training + validation, final_test),
    }
    baseline_metrics = {}
    for name in experiment.config["evaluation"]["baselines"]:
        metrics = calculate_metrics(final_test, baselines[name])
        baseline_metrics[name] = {metric: metrics[metric] for metric in ("brier", "mae", "rmse")}
    local_tz = timezone(timedelta(hours=metadata["utc_offset_hours"]))
    start = datetime.combine(date.fromisoformat(metadata["start_local"]), time.min, local_tz)
    test_start = start + timedelta(days=experiment.final_refit_days)
    test_end = start + timedelta(days=metadata["days"])
    evaluation = evaluate_frozen_model(
        final_test, model, load_policy(policy_path), load_topology(topology_path),
        metadata["scenario_id"], metadata["utc_offset_hours"], output_dir,
        period_start_utc=test_start.astimezone(UTC), period_end_utc=test_end.astimezone(UTC),
    )
    report = context | evaluation | {
        "source": metadata["source"], "phase": "final_test", "model_phase": artifact["phase"],
        "model_type": artifact["model_type"], "model_scope": artifact["model_scope"],
        "model_training_scenario": artifact["scenario_id"], "model_training_days": artifact["training_days"],
        "model_file_sha256": model_hash,
        "training_report_sha256": hashlib.sha256(training_report_path.read_bytes()).hexdigest(),
        "selection_report_sha256": selection_hash,
        "policy_file_sha256": hashlib.sha256(policy_path.read_bytes()).hexdigest(),
        "topology_file_sha256": hashlib.sha256(topology_path.read_bytes()).hexdigest(),
        "test_start_local": test_start.date().isoformat(),
        "test_end_local_exclusive": test_end.date().isoformat(),
        "baseline_metrics": baseline_metrics,
        "baseline_training_scenario": metadata["scenario_id"],
        "baseline_training_days": experiment.final_refit_days,
        "deployment_reference_seed": experiment.config["selection"]["deployment_seed"],
        "is_deployment_reference": artifact["seed"] == experiment.config["selection"]["deployment_seed"],
        "final_test_used": True, "final_test_used_for_selection": False, "holdout_used": False,
        "model_retrained_during_evaluation": False, "policy_adjusted_during_evaluation": False,
        "real_world_predictive_validation": False,
    }
    (output_dir / "final_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--training-report", type=Path, required=True)
    parser.add_argument("--selection-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate_final(args.input_dir, args.model, args.training_report, args.selection_report,
                            args.output_dir, load_experiment(args.experiment))
    print(f"Teste final: {report['scenario_id']} | semente {report['seed']} | {report['zone']['window_count']} janelas")
    print(f"Brier: {report['zone']['metrics']['brier']:.5f} | MAE: {report['zone']['metrics']['mae']:.5f}")
    print(f"Relatório: {args.output_dir / 'final_report.json'}")


if __name__ == "__main__":
    main()
