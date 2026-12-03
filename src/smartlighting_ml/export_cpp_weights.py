"""Gera um header C++ com os pesos escolhidos para o firmware."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from smartlighting_ml.dimming_policy import load_policy
from smartlighting_ml.experiment import Experiment, frozen_input_path, load_experiment
from smartlighting_ml.export_firmware import validate_export_inputs
from smartlighting_ml.model import MODEL_TYPE, load_model


def render_header(
    model_path: Path, policy_path: Path, *, experiment: Experiment | None = None,
    report_path: Path | None = None, selection_report_path: Path | None = None,
    final_report_paths: tuple[Path, ...] = (),
) -> str:
    """Valida modelo e política e produz C++ determinístico."""
    source = model_path.read_bytes()
    artifact = json.loads(source)
    model = load_model(model_path)
    policy = load_policy(policy_path)
    provenance = None
    if experiment is not None:
        if report_path is None:
            raise ValueError("O header do novo protocolo exige o relatório de treinamento final.")
        provenance = validate_export_inputs(model_path, report_path, policy_path, experiment,
                                            selection_report_path, final_report_paths)
    elif report_path is not None or selection_report_path is not None or final_report_paths:
        raise ValueError("Informe --experiment para gerar o header do novo protocolo.")
    elif (artifact.get("model_type") != MODEL_TYPE
            or artifact.get("scenario_id") != "persistent_activity"
            or artifact.get("training_days") != 28
            or artifact.get("data_source") != "synthetic"
            or model.history_minutes != (30,)
            or len(model.weights) != 27):
        raise ValueError("Use o modelo geral de 30 minutos escolhido para o firmware.")

    weights = "\n".join(
        f"    {repr(weight)},  // {feature}"
        for feature, weight in zip(artifact["feature_order"], model.weights, strict=True)
    )
    source_hash = hashlib.sha256(source).hexdigest()
    policy_hash = hashlib.sha256(policy_path.read_bytes()).hexdigest()
    context = ""
    if provenance is not None:
        context = (
            f"// Experimento: {provenance['experiment_id']}; semente: {provenance['seed']}.\n"
            f"// SHA-256 da configuração: {provenance['experiment_config_sha256']}\n"
            f"// SHA-256 da seleção: {provenance['selection_report_sha256']}\n"
            f"// SHA-256 do relatório de treino: {provenance['training_report_sha256']}\n"
            f"// SHA-256 da topologia: {provenance['topology_file_sha256']}\n"
        )
        context += "".join(f"// SHA-256 do teste {item['scenario_id']}: {item['sha256']}\n"
                           for item in provenance["final_evaluation_reports"])
    return (
        "// Gerado por SmartLighting.ML; não edite os pesos manualmente.\n"
        f"// Fonte: {model_path.name} ({artifact['scenario_id']}, {artifact['training_days']} dias).\n"
        f"// SHA-256 do JSON: {source_hash}\n"
        f"// SHA-256 da política: {policy_hash}\n"
        f"{context}"
        "#pragma once\n\n"
        "namespace ActivityModelWeights {\n"
        "constexpr int WeightCount = 27;\n"
        "constexpr int InterceptIndex = 0;\n"
        "constexpr int HourStartIndex = 1;\n"
        "constexpr int WeekendIndex = 25;\n"
        "constexpr int Previous30mIndex = 26;\n\n"
        f"constexpr double StandardAt = {repr(policy.standard_at)};\n"
        f"constexpr double HighAt = {repr(policy.high_at)};\n"
        f"constexpr int LowPwm = {policy.low_pwm};\n"
        f"constexpr int StandardPwm = {policy.standard_pwm};\n"
        f"constexpr int HighPwm = {policy.high_pwm};\n\n"
        "constexpr double Values[WeightCount] = {\n"
        f"{weights}\n"
        "};\n"
        "}  // namespace ActivityModelWeights\n"
    )


def export_cpp_weights(
    model_path: Path, policy_path: Path, output_path: Path, *, experiment: Experiment | None = None,
    report_path: Path | None = None, selection_report_path: Path | None = None,
    final_report_paths: tuple[Path, ...] = (),
) -> None:
    """Grava somente o header de dados; não altera o controle dos LEDs."""
    if experiment is not None and output_path.exists():
        raise ValueError("O header de saída já existe; use outro caminho para preservar a exportação.")
    contents = render_header(model_path, policy_path, experiment=experiment, report_path=report_path,
                             selection_report_path=selection_report_path, final_report_paths=final_report_paths)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(contents, encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--selection-report", type=Path)
    parser.add_argument("--final-report", type=Path, action="append")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    experiment = load_experiment(args.experiment) if args.experiment else None
    if experiment is not None and args.model is None:
        parser.error("Informe --model dos pesos selecionados e avaliados.")
    policy = args.policy or (frozen_input_path(experiment, "policy_path") if experiment else Path("config/dimming_policy.json"))
    export_cpp_weights(args.model or Path("config/firmware_model.json"), policy, args.output,
                        experiment=experiment, report_path=args.report, selection_report_path=args.selection_report,
                        final_report_paths=tuple(args.final_report or ()))
    print(f"Header C++ gerado: {args.output}")


if __name__ == "__main__":
    main()
