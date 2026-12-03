"""Compara, por janela de validação, limites de decisão do brilho."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta, timezone
from pathlib import Path

from smartlighting_ml.dimming_policy import DimmingPolicy, load_policy
from smartlighting_ml.evaluate import load_examples, split_chronologically, split_experiment
from smartlighting_ml.experiment import (
    Experiment, dataset_context, frozen_input_path, load_experiment, validate_training_artifact,
)
from smartlighting_ml.model import HISTORY_COLUMNS, PoissonModel, fit_poisson, load_model

DEFAULT_LOW_THRESHOLDS = (0.05, 0.10, 0.15)
WINDOW_COLUMNS = (
    "scenario_id", "zone_id", "prediction_at_utc", "prediction_at_local", "local_hour", "local_weekday",
    "previous_15m_count", "previous_30m_count", "previous_60m_count",
    "predicted_count", "activity_probability", "observed_next_15m_count",
    "low_below_probability", "high_at_probability", "rest_level", "rest_pwm",
    "fixed_standard_pwm",
)


def compare_thresholds(
    validation: list[dict], model: PoissonModel, policy: DimmingPolicy,
    low_thresholds: tuple[float, ...], scenario_id: str, utc_offset_hours: int,
) -> tuple[list[dict], list[dict]]:
    """Aplica os limites às mesmas previsões, sem treinar ou olhar dias futuros."""
    if not validation or not low_thresholds or len(set(low_thresholds)) != len(low_thresholds):
        raise ValueError("Informe janelas e limites baixos distintos.")
    if any(not 0 < threshold < policy.high_at for threshold in low_thresholds):
        raise ValueError("Cada limite baixo deve ficar entre 0 e o limite alto.")
    ordered = sorted(validation, key=lambda row: (row["prediction_at_utc"], row["zone_id"]))
    local_tz = timezone(timedelta(hours=utc_offset_hours))
    predictions = [(row, *model.predict(row)) for row in ordered]
    active_total = sum(row["next_15m_count"] > 0 for row in ordered)
    records = []
    summaries = []
    for threshold in low_thresholds:
        candidate = replace(policy, standard_at=threshold)
        counts = {level: {"windows": 0, "active": 0} for level in ("low", "standard", "high")}
        pwm_total = 0
        for row, predicted_count, probability in predictions:
            level = candidate.level_for_probability(probability)
            pwm = candidate.pwm_for_probability(probability)
            active = row["next_15m_count"] > 0
            counts[level]["windows"] += 1
            counts[level]["active"] += active
            pwm_total += pwm
            records.append({
                "scenario_id": scenario_id,
                "zone_id": row["zone_id"],
                "prediction_at_utc": row["prediction_at_utc"].isoformat().replace("+00:00", "Z"),
                "prediction_at_local": row["prediction_at_utc"].astimezone(local_tz).isoformat(),
                "local_hour": row["local_hour"],
                "local_weekday": row["local_weekday"],
                "previous_15m_count": row["previous_15m_count"],
                "previous_30m_count": row["previous_30m_count"],
                "previous_60m_count": row["previous_60m_count"],
                "predicted_count": predicted_count,
                "activity_probability": probability,
                "observed_next_15m_count": row["next_15m_count"],
                "low_below_probability": threshold,
                "high_at_probability": policy.high_at,
                "rest_level": level,
                "rest_pwm": pwm,
                "fixed_standard_pwm": policy.standard_pwm,
            })
        summaries.append({
            "low_below_probability": threshold,
            "high_at_probability": policy.high_at,
            "window_count": len(ordered),
            "active_window_count": active_total,
            "levels": {
                level: {
                    **counts[level],
                    "window_share": counts[level]["windows"] / len(ordered),
                    "activity_rate_within_level": (
                        counts[level]["active"] / counts[level]["windows"]
                        if counts[level]["windows"] else None
                    ),
                }
                for level in counts
            },
            "active_windows_in_low_share": counts["low"]["active"] / active_total if active_total else None,
            "mean_rest_pwm_per_zone_window": pwm_total / len(ordered),
            "fixed_standard_pwm_per_zone_window": policy.standard_pwm,
            "mean_pwm_difference_from_fixed_standard": pwm_total / len(ordered) - policy.standard_pwm,
        })
    return records, summaries


def write_validation_report(
    input_dir: Path, training_report_path: Path, policy_path: Path,
    output_dir: Path, low_thresholds: tuple[float, ...] | None = None, *,
    experiment: Experiment | None = None, model_path: Path | None = None,
) -> dict:
    """Reajusta o modelo nos dias 1–21 e avalia brilho somente nos dias 22–28."""
    if experiment is not None:
        if model_path is None:
            raise ValueError("A validação do experimento exige os pesos do candidato.")
        configured = frozen_input_path(experiment, "policy_path")
        if policy_path.read_bytes() != configured.read_bytes():
            raise ValueError("A política informada não corresponde à política congelada.")
        if low_thresholds is not None and low_thresholds != (load_policy(configured).standard_at,):
            raise ValueError("O experimento avalia somente os limites fixos da política.")
        return write_experiment_validation_report(input_dir, model_path, training_report_path,
                                                 output_dir, experiment)
    if model_path is not None:
        raise ValueError("Informe --experiment para avaliar pesos sem reajustá-los.")
    low_thresholds = DEFAULT_LOW_THRESHOLDS if low_thresholds is None else low_thresholds
    metadata, examples = load_examples(input_dir)
    if metadata["scenario_id"] == "holdout" or metadata["days"] != 42:
        raise ValueError("Use apenas um cenário de desenvolvimento com 42 dias; holdout está reservado.")
    training_report = json.loads(training_report_path.read_text(encoding="utf-8"))
    history = training_report.get("history_minutes")
    if (training_report.get("scenario_id") != metadata["scenario_id"]
            or training_report.get("scenario_sha256") != metadata["scenario_sha256"]
            or training_report.get("model_scope") != "general_without_zone_identity"
            or training_report.get("training_days") != 28
            or training_report.get("validation_training_days") != 21
            or training_report.get("validation_days") != 7
            or training_report.get("final_test_used") is not False
            or training_report.get("holdout_used") is not False
            or not isinstance(history, list) or not history
            or any(type(minutes) is not int or minutes not in HISTORY_COLUMNS for minutes in history)):
        raise ValueError("Relatório de treino incompatível com os exemplos.")
    first_28, _, _ = split_chronologically(examples, metadata, 28)
    first_21, validation, _ = split_chronologically(first_28, metadata, 21)
    model = fit_poisson(first_21, tuple(history))
    policy = load_policy(policy_path)
    records, summaries = compare_thresholds(
        validation, model, policy, low_thresholds,
        metadata["scenario_id"], metadata["utc_offset_hours"],
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "window_decisions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=WINDOW_COLUMNS)
        writer.writeheader()
        writer.writerows(records)
    report = {
        "scenario_id": metadata["scenario_id"],
        "source": metadata["source"],
        "scenario_sha256": metadata["scenario_sha256"],
        "model_scope": "general_without_zone_identity",
        "training_days": 21,
        "validation_days": 7,
        "validation_start_local": (date.fromisoformat(metadata["start_local"]) + timedelta(days=21)).isoformat(),
        "validation_end_local_exclusive": (date.fromisoformat(metadata["start_local"]) + timedelta(days=28)).isoformat(),
        "final_test_used": False,
        "holdout_used": False,
        "history_minutes": history,
        "pwm_levels": {"low": policy.low_pwm, "standard": policy.standard_pwm, "high": policy.high_pwm},
        "candidates": summaries,
    }
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def write_experiment_validation_report(
    input_dir: Path, model_path: Path, training_report_path: Path,
    output_dir: Path, experiment: Experiment,
) -> dict:
    """Carrega o candidato de seleção e avalia somente a validação com política fixa."""
    from smartlighting_ml.evaluate_holdout import evaluate_frozen_model
    from smartlighting_ml.topology import load_topology
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError("O diretório de avaliação deve estar vazio.")
    source = model_path.read_bytes()
    artifact = json.loads(source)
    training_report = json.loads(training_report_path.read_text(encoding="utf-8"))
    model_hash = hashlib.sha256(source).hexdigest()
    validate_training_artifact(artifact, training_report, model_hash, experiment, phase="selection")
    model = load_model(model_path)
    metadata, examples = load_examples(input_dir)
    _, validation, _ = split_experiment(examples, metadata, experiment)
    context = dataset_context(input_dir, metadata, experiment)
    if (metadata["seed"] != artifact["seed"]
            or metadata["scenario_id"] not in experiment.config["selection"]["evaluation_scenarios"]):
        raise ValueError("Cenário ou semente de avaliação incompatível com o candidato.")
    if metadata["scenario_id"] == artifact["scenario_id"] and any(
        artifact.get(field) != context[field] for field in ("input_metadata_sha256", "input_examples_sha256")
    ):
        raise ValueError("A base de validação foi alterada após o treinamento do candidato.")
    policy_path = frozen_input_path(experiment, "policy_path")
    topology_path = frozen_input_path(experiment, "topology_path")
    local_tz = timezone(timedelta(hours=metadata["utc_offset_hours"]))
    start = datetime.combine(date.fromisoformat(metadata["start_local"]), time.min, local_tz)
    validation_start = start + timedelta(days=experiment.training_days)
    validation_end = start + timedelta(days=experiment.final_refit_days)
    evaluation = evaluate_frozen_model(
        validation, model, load_policy(policy_path), load_topology(topology_path),
        metadata["scenario_id"], metadata["utc_offset_hours"], output_dir,
        period_start_utc=validation_start.astimezone(UTC), period_end_utc=validation_end.astimezone(UTC),
    )
    report = context | evaluation | {
        "source": metadata["source"], "phase": "validation", "model_phase": artifact["phase"],
        "model_scope": artifact["model_scope"], "history_minutes": artifact["history_minutes"],
        "model_training_scenario": artifact["scenario_id"], "training_days": artifact["training_days"],
        "model_file_sha256": model_hash,
        "training_report_sha256": hashlib.sha256(training_report_path.read_bytes()).hexdigest(),
        "policy_file_sha256": hashlib.sha256(policy_path.read_bytes()).hexdigest(),
        "topology_file_sha256": hashlib.sha256(topology_path.read_bytes()).hexdigest(),
        "validation_start_local": validation_start.date().isoformat(),
        "validation_end_local_exclusive": validation_end.date().isoformat(),
        "candidates": [evaluation["zone"]["decisions"]],
        "model_retrained_during_evaluation": False, "final_test_used": False, "holdout_used": False,
        "policy_adjusted_during_evaluation": False,
        "real_world_predictive_validation": False,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--training-report", type=Path, required=True)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--low-threshold", type=float, action="append")
    args = parser.parse_args()
    experiment = load_experiment(args.experiment) if args.experiment else None
    policy = args.policy or (frozen_input_path(experiment, "policy_path") if experiment else Path("config/dimming_policy.json"))
    thresholds = tuple(args.low_threshold) if args.low_threshold else None
    report = write_validation_report(args.input_dir, args.training_report, policy, args.output_dir,
                                     thresholds, experiment=experiment, model_path=args.model)
    print(f"Cenário: {report['scenario_id']} | Histórico: {report['history_minutes']} min")
    print("Limite baixo  Janelas baixas  Ativas no baixo  Janelas altas  PWM médio")
    for candidate in report["candidates"]:
        levels = candidate["levels"]
        print(
            f"{candidate['low_below_probability']:>11.0%}  "
            f"{levels['low']['windows']:>14}  {levels['low']['active']:>14}  "
            f"{levels['high']['windows']:>13}  "
            f"{candidate['mean_rest_pwm_per_zone_window']:>9.2f}"
        )
    print(f"Janelas e resumo: {args.output_dir}")


if __name__ == "__main__":
    main()
