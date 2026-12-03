"""Compara os dois modelos gerais nas mesmas janelas de validação sintética."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, stdev

from smartlighting_ml.dimming_policy import DimmingPolicy, load_policy
from smartlighting_ml.evaluate import (
    calculate_metrics, hour_zone_predictions, load_examples, select_training_window,
    split_chronologically, split_experiment,
)
from smartlighting_ml.experiment import Experiment, dataset_context, load_experiment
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
    args = parser.parse_args()
    if args.experiment:
        if args.policy:
            parser.error("Use policy_path do experimento; não sobrescreva a política congelada.")
        experiment = load_experiment(args.experiment)
        namespace = experiment.config["output_namespace"]
        processed_dir = args.processed_dir or experiment.resolve_path(f"data/processed/{namespace}")
        output = args.output or experiment.resolve_path(f"data/evaluated/{namespace}/model_comparison.json")
        if output.exists():
            parser.error("O relatório de saída já existe; informe outro caminho para preservar a seleção.")
        report = compare_experiment(processed_dir, experiment, include_learning_curve=args.learning_curve)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(f"Selecionado: {report['selected_scenario']} | semente de exportação: {report['deployment_seed']}")
        print(f"Relatório de validação: {output}")
        return
    if args.learning_curve:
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
