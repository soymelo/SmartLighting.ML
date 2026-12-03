"""Compara os dois modelos gerais nas mesmas janelas de validação sintética."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import UTC, date, datetime, time, timedelta, timezone
from pathlib import Path
from statistics import fmean, stdev

from smartlighting_ml.dimming_policy import DimmingPolicy, load_policy
from smartlighting_ml.evaluate import (
    calculate_metrics, hour_zone_predictions, load_examples, select_training_window,
    split_chronologically, split_experiment,
)
from smartlighting_ml.experiment import Experiment, dataset_context, load_experiment
from smartlighting_ml.generate_experiment import plan_generation
from smartlighting_ml.model import fit_poisson


SCENARIOS = ("development", "persistent_activity")


def summarize_decisions(rows: list[dict], predictions: list[tuple[float, float]],
                        policy: DimmingPolicy) -> dict:
    """Conta o repouso escolhido antes de cada janela e o movimento observado depois."""
    levels = {level: {"windows": 0, "active_windows": 0}
              for level in ("low", "standard", "high")}
    pwm_total = 0
    for row, (_, probability) in zip(rows, predictions, strict=True):
        level = policy.level_for_probability(probability)
        levels[level]["windows"] += 1
        levels[level]["active_windows"] += row["next_15m_count"] > 0
        pwm_total += policy.pwm_for_probability(probability)
    return {"levels": levels, "mean_zone_pwm": pwm_total / len(rows)}


def compare_models(processed_dir: Path, policy_path: Path) -> dict:
    """Treina em 21 dias e cruza os modelos com os mesmos 7 dias seguintes."""
    datasets = {}
    for scenario in SCENARIOS:
        metadata, examples = load_examples(processed_dir / scenario)
        if (metadata["scenario_id"] != scenario or metadata["days"] != 42
                or metadata["source"] != "synthetic"):
            raise ValueError(f"Cenário de desenvolvimento inválido: {scenario}.")
        first_28, _, _ = split_chronologically(examples, metadata, 28)
        training, validation, _ = split_chronologically(first_28, metadata, 21)
        datasets[scenario] = {"metadata": metadata, "training": training,
                              "validation": validation}

    if (datasets[SCENARIOS[0]]["metadata"]["start_local"]
            != datasets[SCENARIOS[1]]["metadata"]["start_local"]):
        raise ValueError("Os cenários devem cobrir os mesmos dias de validação.")

    policy = load_policy(policy_path)
    models = {name: fit_poisson(data["training"], (30,))
              for name, data in datasets.items()}
    results = {}
    for scenario, data in datasets.items():
        validation = data["validation"]
        results[scenario] = {
            "validation_windows": len(validation),
            "active_windows": sum(row["next_15m_count"] > 0 for row in validation),
            "models": {},
        }
        for trained_on, model in models.items():
            predictions = [model.predict(row) for row in validation]
            metrics = calculate_metrics(validation, predictions)
            results[scenario]["models"][trained_on] = {
                "brier": metrics["brier"],
                "mae": metrics["mae"],
                **summarize_decisions(validation, predictions, policy),
            }
    return {
        "method": "21 dias de treino por cenário; mesmos 7 dias seguintes de validação cruzada",
        "training_days": 21,
        "validation_days": 7,
        "history_minutes": 30,
        "policy": {"low_below": policy.standard_at, "high_at": policy.high_at,
                   "pwm": {"low": policy.low_pwm, "standard": policy.standard_pwm,
                           "high": policy.high_pwm}},
        "scenario_sha256": {name: data["metadata"]["scenario_sha256"]
                            for name, data in datasets.items()},
        "final_test_used": False,
        "holdout_used": False,
        "results": results,
    }


def rank_candidates(results: list[dict], experiment: Experiment) -> tuple[str, dict]:
    """Exige a matriz completa e escolhe por Brier, MAE e ordem declarada."""
    selection = experiment.config["selection"]
    candidates = selection["candidate_training_scenarios"]
    scenarios = selection["evaluation_scenarios"]
    seeds = experiment.config["generation"]["seeds"]
    expected = {(candidate, scenario, seed)
                for candidate in candidates for scenario in scenarios for seed in seeds}
    cells = {}
    for result in results:
        if result.get("training_days") != experiment.training_days:
            continue
        key = (result.get("trained_on"), result.get("evaluated_on"), result.get("seed"))
        if key not in expected or key in cells:
            raise ValueError("Comparação contém cenário/semente inesperado ou resultado duplicado.")
        metrics = result.get("metrics", {})
        if any(type(metrics.get(name)) not in (int, float)
               or not math.isfinite(metrics[name]) or metrics[name] < 0
               for name in ("brier", "mae", "rmse")):
            raise ValueError("Métricas de seleção ausentes ou inválidas.")
        cells[key] = metrics
    if set(cells) != expected:
        raise ValueError("A seleção exige todos os cenários e todas as sementes previstos.")
    aggregates = {}
    for candidate in candidates:
        seed_means = {
            seed: {name: fmean(cells[(candidate, scenario, seed)][name] for scenario in scenarios)
                   for name in ("brier", "mae", "rmse")}
            for seed in seeds
        }
        aggregates[candidate] = {
            "cells": len(scenarios) * len(seeds),
            "by_seed": [{"seed": seed, "metrics": metrics} for seed, metrics in seed_means.items()],
            "metrics": {
                name: {
                    "mean": fmean(metrics[name] for metrics in seed_means.values()),
                    "sample_std_across_seed_means": (
                        stdev(metrics[name] for metrics in seed_means.values()) if len(seeds) > 1 else None
                    ),
                }
                for name in ("brier", "mae", "rmse")
            },
        }
    selected = min(candidates, key=lambda candidate: (
        aggregates[candidate]["metrics"]["brier"]["mean"],
        aggregates[candidate]["metrics"]["mae"]["mean"],
        candidates.index(candidate),
    ))
    return selected, aggregates


def validate_selection_report(report: dict, experiment: Experiment) -> str:
    """Reconfere a seleção antes de permitir reajustar os pesos finais."""
    config = experiment.config
    if (report.get("experiment_id") != config["experiment_id"]
            or report.get("experiment_config_sha256") != experiment.config_sha256
            or report.get("phase") != "selection"
            or report.get("selection_status") != "complete"
            or report.get("final_test_used") is not False
            or report.get("holdout_used") is not False
            or report.get("training_days") != experiment.training_days
            or report.get("validation_days") != experiment.validation_days
            or report.get("seeds") != config["generation"]["seeds"]
            or report.get("policy_file_sha256") != config["frozen_inputs_sha256"][config["policy_path"]]):
        raise ValueError("Relatório de seleção incompatível com o experimento ou com o teste reservado.")
    if not isinstance(report.get("results"), list) or not isinstance(report.get("datasets"), list):
        raise ValueError("Relatório de seleção sem resultados ou identificação das bases.")
    selected, aggregates = rank_candidates(report["results"], experiment)
    if (report.get("selected_scenario") != selected or report.get("aggregates") != aggregates
            or report.get("deployment_seed") != config["selection"]["deployment_seed"]):
        raise ValueError("A escolha registrada não corresponde às métricas de validação.")
    expected = {(scenario, seed)
                for scenario in set(config["selection"]["candidate_training_scenarios"]
                                    + config["selection"]["evaluation_scenarios"])
                for seed in config["generation"]["seeds"]}
    keys = [(item.get("scenario_id"), item.get("seed")) for item in report["datasets"]]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Identificação das bases incompleta ou duplicada na seleção.")
    for item in report["datasets"]:
        if (item.get("experiment_config_sha256") != experiment.config_sha256
                or any(not isinstance(item.get(field), str) or len(item[field]) != 64
                       for field in ("input_metadata_sha256", "input_examples_sha256"))):
            raise ValueError("Identificação dos arquivos de seleção inválida.")
    return selected


def _cohort_identity(rows: list[dict], zones: set[str], start: datetime, end: datetime) -> dict:
    """Confere a grade de zona/horário sem calcular estatísticas dos alvos."""
    step = timedelta(minutes=15)
    expected = len(zones) * ((end - start) // step)
    if len(rows) != expected:
        raise ValueError("Quantidade de exemplos incompatível com o intervalo do recorte.")
    next_by_zone = {zone: start for zone in zones}
    digest = hashlib.sha256()
    for row in rows:
        zone, timestamp = row["zone_id"], row["prediction_at_utc"]
        if zone not in next_by_zone or timestamp != next_by_zone[zone] or timestamp >= end:
            raise ValueError("Recorte com lacuna, duplicação ou horário fora da fronteira prevista.")
        next_by_zone[zone] += step
        digest.update(f"{zone}|{timestamp.isoformat()}\n".encode("utf-8"))
    if any(timestamp != end for timestamp in next_by_zone.values()):
        raise ValueError("O recorte não cobre todas as zonas até a fronteira prevista.")
    return {"examples": len(rows), "identity_sha256": digest.hexdigest(),
            "first_prediction_utc": start.isoformat(), "last_prediction_utc": (end - step).isoformat()}


def plan_learning_curve(processed_dir: Path, experiment: Experiment) -> dict:
    """Confere os recortes e a validação comum sem ajustar ou selecionar modelos."""
    config = experiment.config
    generation_path = experiment.resolve_path(plan_generation(experiment)["report_path"])
    generation_source = generation_path.read_bytes()
    generation = json.loads(generation_source)
    expected = {(scenario, seed) for scenario in experiment.scenarios for seed in config["generation"]["seeds"]}
    identities = [(run["scenario_id"], run["seed"]) for run in generation["runs"]]
    if (generation.get("status") != "complete" or generation.get("experiment_config_sha256") != experiment.config_sha256
            or len(identities) != len(expected) or set(identities) != expected):
        raise ValueError("O planejamento exige todas as bases geradas na mesma configuração.")
    source_runs = {(run["scenario_id"], run["seed"]): run for run in generation["runs"]}
    sizes = sorted(set(config["learning_curve"]["training_days"] + [experiment.training_days]))
    datasets, cohorts = [], []
    for scenario in experiment.scenarios:
        zones = {sensor["zone_id"] for sensor in experiment.scenarios[scenario]["sensors"]}
        for seed in config["generation"]["seeds"]:
            source_run = source_runs[(scenario, seed)]
            if source_run.get("status") != "complete":
                raise ValueError("Uma execução de geração não está concluída.")
            for relative_path, expected_hash in source_run["files_sha256"].items():
                with experiment.resolve_path(relative_path).open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected_hash:
                        raise ValueError(f"Arquivo alterado desde a geração: {relative_path}.")
            input_dir = processed_dir / scenario / f"seed_{seed}"
            metadata, examples = load_examples(input_dir)
            training, validation, final_test = split_experiment(examples, metadata, experiment)
            context = dataset_context(input_dir, metadata, experiment)
            if (metadata["scenario_id"] != scenario or metadata["seed"] != seed
                    or any(context[field] != source_run[field]
                           for field in ("input_examples_sha256", "input_metadata_sha256"))):
                raise ValueError("A identificação da base diverge da geração registrada.")
            local_tz = timezone(timedelta(hours=metadata["utc_offset_hours"]))
            start = datetime.combine(date.fromisoformat(metadata["start_local"]), time.min, local_tz)
            validation_start = start + timedelta(days=experiment.training_days)
            test_start = start + timedelta(days=experiment.final_refit_days)
            end = start + timedelta(days=metadata["days"])
            validation_identity = _cohort_identity(validation, zones, validation_start.astimezone(UTC), test_start.astimezone(UTC))
            final_identity = _cohort_identity(final_test, zones, test_start.astimezone(UTC), end.astimezone(UTC))
            datasets.append(context | {"validation": validation_identity,
                                       "final_test_examples_reserved": final_identity["examples"]})
            for days in sizes:
                selected = training if days == experiment.training_days else select_training_window(
                    training, metadata, experiment, days,
                )
                nominal_start = validation_start - timedelta(days=days)
                # A primeira hora da base é histórico inicial. Os recortes
                # posteriores já possuem esse histórico antes de seu início.
                available_start = max(nominal_start, start + timedelta(hours=1))
                identity = _cohort_identity(selected, zones, available_start.astimezone(UTC), validation_start.astimezone(UTC))
                cohorts.append({
                    "scenario_id": scenario, "seed": seed, "training_days": days,
                    "training_examples": identity["examples"],
                    "training_start_local": nominal_start.isoformat(),
                    "training_end_local_exclusive": validation_start.isoformat(),
                    "first_training_prediction_utc": identity["first_prediction_utc"],
                    "last_training_prediction_utc": identity["last_prediction_utc"],
                    "training_identity_sha256": identity["identity_sha256"],
                    "validation_examples": validation_identity["examples"],
                    "validation_start_local": validation_start.isoformat(),
                    "validation_end_local_exclusive": test_start.isoformat(),
                    "validation_identity_sha256": validation_identity["identity_sha256"],
                    "final_test_examples_reserved": final_identity["examples"],
                })
            del examples, training, validation, final_test, selected
    fits = len(config["selection"]["candidate_training_scenarios"]) * len(config["generation"]["seeds"]) * len(sizes)
    return {
        "schema_version": 1, "experiment_id": config["experiment_id"],
        "experiment_config_sha256": experiment.config_sha256,
        "generation_report_sha256": hashlib.sha256(generation_source).hexdigest(),
        "planner_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "created_at_utc": datetime.now(UTC).isoformat(), "training_sizes_days": sizes,
        "datasets": datasets, "cohorts": cohorts, "planned_model_fits": fits,
        "planned_model_evaluations": fits * len(config["selection"]["evaluation_scenarios"]),
        "planned_baseline_evaluations": len(config["evaluation"]["baselines"]) * len(config["selection"]["evaluation_scenarios"])
                                       * len(config["generation"]["seeds"]) * len(sizes),
        "same_validation_across_training_sizes": True,
        "model_training_performed": False, "model_selection_performed": False, "final_test_evaluated": False,
        "notes": ["As identidades dos recortes usam somente zona e horário; os hashes dos arquivos identificam os respectivos valores.",
                  "A conferência do teste final é estrutural, sem métricas ou escolha de candidatos.",
                  "Os recortes de 21, 90 e 365 dias são comparações de volume; os candidatos de seleção continuam com 550 dias no protocolo atual."],
    }


def compare_experiment(
    processed_dir: Path, experiment: Experiment, *, include_learning_curve: bool = False,
) -> dict:
    """Compara somente na validação; processa uma semente por vez."""
    config = experiment.config
    selection = config["selection"]
    policy_path = experiment.resolve_path(config["policy_path"])
    if hashlib.sha256(policy_path.read_bytes()).hexdigest() != config["frozen_inputs_sha256"][config["policy_path"]]:
        raise ValueError("A política foi alterada após carregar o experimento.")
    policy = load_policy(policy_path)
    sizes = sorted(set(config["learning_curve"]["training_days"] + [experiment.training_days])) if include_learning_curve else [experiment.training_days]
    scenario_names = list(dict.fromkeys(selection["candidate_training_scenarios"] + selection["evaluation_scenarios"]))
    contexts, results, baseline_results = [], [], []
    for seed in config["generation"]["seeds"]:
        datasets = {}
        for scenario in scenario_names:
            input_dir = processed_dir / scenario / f"seed_{seed}"
            metadata, examples = load_examples(input_dir)
            training, validation, _ = split_experiment(examples, metadata, experiment)
            if metadata["scenario_id"] != scenario or metadata["seed"] != seed:
                raise ValueError("Cenário ou semente da base não corresponde ao diretório esperado.")
            contexts.append(dataset_context(input_dir, metadata, experiment))
            datasets[scenario] = {"metadata": metadata, "training": training, "validation": validation}
            del examples
        for days in sizes:
            training_sets = {
                scenario: (data["training"] if days == experiment.training_days else select_training_window(
                    data["training"], data["metadata"], experiment, days,
                )) for scenario, data in datasets.items()
            }
            settings = config["model"]
            models = {scenario: fit_poisson(training_sets[scenario], tuple(settings["history_minutes"]),
                                            **settings["regressor"])
                      for scenario in selection["candidate_training_scenarios"]}
            for scenario in selection["evaluation_scenarios"]:
                validation = datasets[scenario]["validation"]
                for trained_on, model in models.items():
                    predictions = [model.predict(row) for row in validation]
                    metrics = calculate_metrics(validation, predictions)
                    results.append({
                        "trained_on": trained_on, "evaluated_on": scenario, "seed": seed,
                        "training_days": days, "validation_examples": len(validation),
                        "metrics": {name: metrics[name] for name in ("brier", "mae", "rmse")},
                        **summarize_decisions(validation, predictions, policy),
                    })
                baselines = {
                    "zero": [(0.0, 0.0)] * len(validation),
                    "zona_hora": hour_zone_predictions(training_sets[scenario], validation),
                    "ultima_janela": [(float(row["previous_15m_count"]), float(row["previous_15m_count"] > 0))
                                      for row in validation],
                }
                for name in config["evaluation"]["baselines"]:
                    metrics = calculate_metrics(validation, baselines[name])
                    baseline_results.append({
                        "baseline": name, "trained_on": scenario, "evaluated_on": scenario,
                        "seed": seed, "training_days": days, "validation_examples": len(validation),
                        "metrics": {metric: metrics[metric] for metric in ("brier", "mae", "rmse")},
                    })
        del datasets, training_sets
    selected, aggregates = rank_candidates(results, experiment)
    report = {
        "experiment_id": config["experiment_id"], "experiment_config_sha256": experiment.config_sha256,
        "phase": "selection", "selection_status": "complete", "training_days": experiment.training_days,
        "validation_days": experiment.validation_days, "seeds": config["generation"]["seeds"],
        "history_minutes": config["model"]["history_minutes"], "regressor": config["model"]["regressor"],
        "learning_curve_included": include_learning_curve,
        "policy_file_sha256": config["frozen_inputs_sha256"][config["policy_path"]],
        "policy": {"low_below": policy.standard_at, "high_at": policy.high_at,
                   "pwm": {"low": policy.low_pwm, "standard": policy.standard_pwm, "high": policy.high_pwm}},
        "datasets": contexts, "results": results, "baseline_results": baseline_results,
        "aggregates": aggregates, "selected_scenario": selected,
        "deployment_seed": selection["deployment_seed"], "seed_selected_by_score": False,
        "final_test_used": False, "holdout_used": False,
    }
    validate_selection_report(report, experiment)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--learning-curve", action="store_true")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if args.experiment:
        if args.policy:
            parser.error("Use policy_path do experimento; não sobrescreva a política congelada.")
        experiment = load_experiment(args.experiment)
        namespace = experiment.config["output_namespace"]
        processed_dir = args.processed_dir or experiment.resolve_path(f"data/processed/{namespace}")
        if args.plan:
            if args.learning_curve:
                parser.error("Use --plan para conferir os recortes ou --learning-curve para executar os ajustes.")
            output = args.output or experiment.resolve_path(f"experiments/{namespace}/learning_curve/cohort_plan.json")
            table_path = output.with_suffix(".csv")
            if output.suffix != ".json" or output.exists() or table_path.exists():
                parser.error("Use saídas novas e extensão .json para preservar o planejamento.")
            report = plan_learning_curve(processed_dir, experiment)
            output.parent.mkdir(parents=True, exist_ok=True)
            with table_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(report["cohorts"][0]))
                writer.writeheader()
                writer.writerows(report["cohorts"])
            report["cohort_table_sha256"] = hashlib.sha256(table_path.read_bytes()).hexdigest()
            output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
            print(f"Recortes conferidos: {len(report['cohorts'])}; ajustes planejados: {report['planned_model_fits']}; nenhum treinamento executado.")
            print(f"Plano: {output}")
            return
        output = args.output or experiment.resolve_path(f"data/evaluated/{namespace}/model_comparison.json")
        if output.exists():
            parser.error("O relatório de saída já existe; informe outro caminho para preservar a seleção.")
        report = compare_experiment(processed_dir, experiment, include_learning_curve=args.learning_curve)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(f"Selecionado: {report['selected_scenario']} | semente de exportação: {report['deployment_seed']}")
        print(f"Relatório de validação: {output}")
        return
    if args.learning_curve or args.plan:
        parser.error("Informe --experiment para avaliar a curva de aprendizado.")
    output = args.output or Path("data/evaluated/model_comparison.json")
    report = compare_models(args.processed_dir or Path("data/processed"), args.policy or Path("config/dimming_policy.json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Avaliação sintética cruzada: 21 dias de treino e 7 de validação")
    for scenario, result in report["results"].items():
        print(f"Cenário de teste: {scenario} | {result['validation_windows']} janelas | "
              f"{result['active_windows']} ativas")
        for trained_on, scores in result["models"].items():
            low = scores["levels"]["low"]
            high = scores["levels"]["high"]
            print(f"  Treinado em {trained_on}: Brier {scores['brier']:.5f} | "
                  f"MAE {scores['mae']:.5f} | PWM {report['policy']['pwm']['low']}: {low['windows']} "
                  f"({low['active_windows']} ativas) | PWM {report['policy']['pwm']['high']}: {high['windows']} "
                  f"({high['active_windows']} ativas)")
    print(f"Relatório: {output}")


if __name__ == "__main__":
    main()
