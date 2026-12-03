"""Exporta o modelo geral escolhido"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

from smartlighting_ml.evaluate import calculate_metrics, load_examples, split_chronologically, split_experiment
from smartlighting_ml.experiment import Experiment, dataset_context, load_experiment
from smartlighting_ml.model import fit_poisson

HISTORY_MINUTES = (30,)


def _train_legacy(input_dir: Path, output_dir: Path) -> dict:
    """Confere a validação e ajusta pesos gerais com os primeiros 28 dias."""
    metadata, examples = load_examples(input_dir)
    if metadata["scenario_id"] == "holdout" or metadata["days"] != 42:
        raise ValueError("Use um cenário de desenvolvimento com 42 dias; holdout está reservado.")
    first_28, _, _ = split_chronologically(examples, metadata, 28)
    first_21, validation, _ = split_chronologically(first_28, metadata, 21)
    validation_model = fit_poisson(first_21, HISTORY_MINUTES)
    validation_metrics = calculate_metrics(
        validation, [validation_model.predict(row) for row in validation],
    )
    model = fit_poisson(first_28, HISTORY_MINUTES)
    trained_zones = sorted({row["zone_id"] for row in first_28})
    report = {
        "scenario_id": metadata["scenario_id"],
        "source": metadata["source"],
        "scenario_sha256": metadata["scenario_sha256"],
        "model_scope": "general_without_zone_identity",
        "history_minutes": list(HISTORY_MINUTES),
        "training_days": 28,
        "validation_days": 7,
        "validation_training_days": 21,
        "training_examples": len(first_28),
        "validation_examples": len(validation),
        "trained_zone_ids_for_provenance": trained_zones,
        "validation": validation_metrics,
        "final_test_used": False,
        "holdout_used": False,
    }
    artifact = model.as_dict() | {
        "scenario_id": metadata["scenario_id"],
        "scenario_sha256": metadata["scenario_sha256"],
        "training_days": 28,
        "data_source": metadata["source"],
        "trained_zone_ids_for_provenance": trained_zones,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    (output_dir / "model.json").write_text(
        json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    return report


def train_model(
    input_dir: Path, output_dir: Path, *, experiment: Experiment | None = None,
    stage: str = "selection", selection_report_path: Path | None = None,
) -> dict:
    """Separa o ajuste de seleção do reajuste final autorizado pela comparação."""
    if experiment is None:
        if stage != "selection" or selection_report_path is not None:
            raise ValueError("Informe --experiment para separar as etapas do novo protocolo.")
        return _train_legacy(input_dir, output_dir)
    if stage not in ("selection", "final-refit"):
        raise ValueError("Etapa inválida; use selection ou final-refit.")
    if stage == "selection" and selection_report_path is not None:
        raise ValueError("O relatório de seleção é utilizado somente no reajuste final.")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError("O diretório de saída deve estar vazio para não substituir outra etapa.")
    metadata, examples = load_examples(input_dir)
    training, validation, _ = split_experiment(examples, metadata, experiment)
    context = dataset_context(input_dir, metadata, experiment)
    candidates = experiment.config["selection"]["candidate_training_scenarios"]
    if metadata["scenario_id"] not in candidates:
        raise ValueError("O cenário não é candidato de treinamento neste protocolo.")
    selection_hash = None
    manifest_hash = None
    if stage == "final-refit":
        if selection_report_path is None:
            raise ValueError("O reajuste final exige o relatório da comparação de seleção.")
        from smartlighting_ml.compare_models import validate_selection_report
        selection_source = selection_report_path.read_bytes()
        selection = json.loads(selection_source)
        selected = validate_selection_report(selection, experiment)
        if metadata["scenario_id"] != selected:
            raise ValueError("O cenário de treinamento não corresponde ao candidato escolhido.")
        matched = [item for item in selection["datasets"]
                   if item["scenario_id"] == metadata["scenario_id"] and item["seed"] == metadata["seed"]]
        if len(matched) != 1 or any(matched[0].get(key) != context[key]
                                   for key in ("input_metadata_sha256", "input_examples_sha256")):
            raise ValueError("A base do reajuste não corresponde aos arquivos usados na seleção.")
        selection_hash = hashlib.sha256(selection_source).hexdigest()
        from smartlighting_ml.selection import validate_frozen_selection
        manifest_hash = validate_frozen_selection(experiment, selection_report_path, selected, input_dir, context)
        fitting_rows = training + validation
        training_days = experiment.final_refit_days
        phase = "final_refit"
    else:
        fitting_rows = training
        training_days = experiment.training_days
        phase = "selection"
    settings = experiment.config["model"]
    history = tuple(settings["history_minutes"])
    model = fit_poisson(fitting_rows, history, **settings["regressor"])
    # O reajuste já conhece as respostas da validação: não publicamos outra
    # métrica nesse mesmo período como se fosse uma avaliação independente.
    validation_metrics = None
    if stage == "selection":
        metrics = calculate_metrics(validation, [model.predict(row) for row in validation])
        validation_metrics = {name: metrics[name] for name in ("brier", "mae", "rmse")}
    start = date.fromisoformat(metadata["start_local"])
    common = context | {
        "phase": phase,
        "model_scope": "general_without_zone_identity",
        "history_minutes": list(history),
        "regressor": settings["regressor"],
        "training_days": training_days,
        "training_start_local": start.isoformat(),
        "training_end_local_exclusive": (start + timedelta(days=training_days)).isoformat(),
        "selection_report_sha256": selection_hash,
        "selection_manifest_sha256": manifest_hash,
        "final_test_used": False,
        "holdout_used": False,
        "trained_zone_ids_for_provenance": sorted({row["zone_id"] for row in fitting_rows}),
    }
    artifact = model.as_dict() | common | {"data_source": metadata["source"]}
    encoded = json.dumps(artifact, indent=2, ensure_ascii=False) + "\n"
    report = common | {
        "source": metadata["source"],
        "training_examples": len(fitting_rows),
        "validation_examples": len(validation) if stage == "selection" else 0,
        "validation_start_local": (start + timedelta(days=experiment.training_days)).isoformat(),
        "validation_end_local_exclusive": (start + timedelta(days=experiment.final_refit_days)).isoformat(),
        "validation": validation_metrics,
        "model_file_sha256": hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "model.json").write_text(encoded, encoding="utf-8", newline="\n")
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--stage", choices=("selection", "final-refit"), default="selection")
    parser.add_argument("--selection-report", type=Path)
    args = parser.parse_args()
    experiment = load_experiment(args.experiment) if args.experiment else None
    report = train_model(args.input_dir, args.output_dir, experiment=experiment,
                         stage=args.stage, selection_report_path=args.selection_report)
    validation = report["validation"]
    score = f"{validation['brier']:.5f}" if validation is not None else "não reavaliada no reajuste"
    print(
        f"Cenário: {report['scenario_id']} | ajuste geral: {report['training_days']} dias | "
        f"histórico: {report['history_minutes']} min | Brier de validação: "
        f"{score}"
    )
    print(f"Modelo e relatório: {args.output_dir}")


if __name__ == "__main__":
    main()
