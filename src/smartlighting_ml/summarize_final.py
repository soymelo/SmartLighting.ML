"""Consolida os relatórios finais existentes sem retreinar ou reavaliar modelos."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from statistics import fmean

from smartlighting_ml.compare_models import validate_selection_report
from smartlighting_ml.experiment import Experiment, load_experiment
from smartlighting_ml.summarize_learning_curve import METRICS, _statistics


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def consolidate_final(reports: list[dict], experiment: Experiment, selected: str,
                      model_hashes: dict[int, str]) -> list[dict]:
    config = experiment.config
    scenarios = config["selection"]["evaluation_scenarios"]
    seeds = config["generation"]["seeds"]
    expected = {(scenario, seed) for scenario in scenarios for seed in seeds}
    identities = [(report["scenario_id"], report["seed"]) for report in reports]
    if len(identities) != len(expected) or set(identities) != expected:
        raise ValueError("Relatórios finais incompletos, duplicados ou de cenário/semente inesperados.")
    start = date.fromisoformat(config["generation"]["start_local"])
    test_start = (start + timedelta(days=experiment.final_refit_days)).isoformat()
    test_end = (start + timedelta(days=config["generation"]["days"])).isoformat()
    methods = ["poisson", *config["evaluation"]["baselines"]]
    cells = {}
    for report in reports:
        scenario, seed = report["scenario_id"], report["seed"]
        expected_count = config["temporal_split"]["final_test_days"] * 96 * len(
            {sensor["zone_id"] for sensor in experiment.scenarios[scenario]["sensors"]})
        if (report.get("experiment_id") != config["experiment_id"]
                or report.get("experiment_config_sha256") != experiment.config_sha256
                or report.get("phase") != "final_test" or report.get("model_phase") != "final_refit"
                or report.get("model_training_scenario") != selected
                or report.get("model_training_days") != experiment.final_refit_days
                or report.get("test_start_local") != test_start or report.get("test_end_local_exclusive") != test_end
                or report["zone"]["window_count"] != expected_count
                or report.get("model_file_sha256") != model_hashes.get(seed)
                or report.get("final_test_used") is not True
                or report.get("final_test_used_for_selection") is not False
                or report.get("model_retrained_during_evaluation") is not False
                or report.get("policy_adjusted_during_evaluation") is not False
                or report.get("is_deployment_reference") is not (seed == config["selection"]["deployment_seed"])
                or set(report["baseline_metrics"]) != set(config["evaluation"]["baselines"])):
            raise ValueError("Relatório final incompatível com o período, pesos ou protocolo congelado.")
        for method in methods:
            metrics = report["zone"]["metrics"] if method == "poisson" else report["baseline_metrics"][method]
            if (set(metrics) != set(METRICS)
                    or any(type(metrics[name]) not in (int, float) or not math.isfinite(metrics[name])
                           or metrics[name] < 0 for name in METRICS) or metrics["brier"] > 1):
                raise ValueError("Métrica final inválida.")
            cells[(scenario, seed, method)] = metrics
    rows = []
    deployment_seed = config["selection"]["deployment_seed"]
    for scenario in [*scenarios, "all"]:
        scope = scenarios if scenario == "all" else [scenario]
        for method in methods:
            means = {seed: {metric: fmean(cells[(name, seed, method)][metric] for name in scope)
                            for metric in METRICS} for seed in seeds}
            rows.append({"evaluated_on": scenario, "method": method, "seeds": len(seeds),
                         "evaluation_scenarios": len(scope), "deployment_seed": deployment_seed,
                         **_statistics(list(means.values()), METRICS),
                         **{f"{metric}_deployment_seed": means[deployment_seed][metric] for metric in METRICS}})
    return rows


def summarize_final(experiment: Experiment, output_dir: Path) -> dict:
    if output_dir.exists():
        raise ValueError("A pasta de saída já existe; use outra para preservar os resultados.")
    folder = experiment.resolve_path(f"experiments/{experiment.config['output_namespace']}")
    execution_path, refit_path = folder / "final_test_execution.json", folder / "final_refit_execution.json"
    execution = json.loads(execution_path.read_text(encoding="utf-8"))
    refit = json.loads(refit_path.read_text(encoding="utf-8"))
    if execution.get("status") != "complete" or refit.get("status") != "complete":
        raise ValueError("O treinamento e a avaliação finais precisam estar completos.")
    for record in (execution, refit):
        for name, expected in record["sources_sha256"].items():
            if _sha256(experiment.resolve_path(name)) != expected:
                raise ValueError(f"Fonte alterada após a execução: {name}.")
    selection_path = folder / "learning_curve/model_comparison.json"
    selected = validate_selection_report(json.loads(selection_path.read_text(encoding="utf-8")), experiment)
    model_hashes = {}
    training_hashes = {}
    for run in refit["runs"]:
        model_dir = experiment.resolve_path(run["output_dir"])
        if (_sha256(model_dir / "model.json") != run["model_file_sha256"]
                or _sha256(model_dir / "report.json") != run["training_report_sha256"]):
            raise ValueError("Pesos ou relatório de reajuste alterados após o treinamento final.")
        model_hashes[run["seed"]] = run["model_file_sha256"]
        training_hashes[run["seed"]] = run["training_report_sha256"]
    if len(refit["runs"]) != len(model_hashes) or set(model_hashes) != set(experiment.config["generation"]["seeds"]):
        raise ValueError("Identificação dos três modelos finais incompleta ou duplicada.")
    reports, links = [], []
    for run in execution["runs"]:
        path = experiment.resolve_path(run["preserved_final_report"])
        if _sha256(path) != run["final_report_sha256"]:
            raise ValueError("Relatório final alterado após a avaliação.")
        report = json.loads(path.read_text(encoding="utf-8"))
        if (report["scenario_id"] != run["evaluated_on"] or report["seed"] != run["seed"]
                or report["model_file_sha256"] != run["model_file_sha256"]
                or _sha256(experiment.resolve_path(run["model_path"])) != run["model_file_sha256"]
                or _sha256(experiment.resolve_path(run["training_report_path"])) != training_hashes[run["seed"]]
                or report["training_report_sha256"] != training_hashes[run["seed"]]
                or report["selection_report_sha256"] != _sha256(selection_path)):
            raise ValueError("A avaliação não corresponde aos artefatos identificados na execução.")
        reports.append(report)
        links.append({key: run[key] for key in ("evaluated_on", "seed", "model_path", "training_report_path",
                                                "model_file_sha256", "preserved_final_report", "final_report_sha256")})
    rows = consolidate_final(reports, experiment, selected, model_hashes)
    output_dir.mkdir(parents=True)
    table = output_dir / "metrics_summary.csv"
    with table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"schema_version": 1, "stage": "6.3", "experiment_id": experiment.config["experiment_id"],
               "created_at_utc": datetime.now(UTC).isoformat(), "source_evaluations": len(reports),
               "table_rows": len(rows), "deployment_seed": experiment.config["selection"]["deployment_seed"],
               "sources_sha256": {path.relative_to(experiment.project_root).as_posix(): _sha256(path)
                                  for path in (execution_path, refit_path, selection_path)},
               "summary_code_sha256": _sha256(Path(__file__)),
               "statistics_code_sha256": _sha256(Path(__file__).with_name("summarize_learning_curve.py")),
               "table_sha256": _sha256(table), "evaluations": links,
               "aggregation": "Por cenário: média e desvio padrão amostral entre sementes. Em all: média dos cenários dentro de cada semente, seguida de média e desvio entre sementes.",
               "notes": ["O desvio é descritivo; não é intervalo de confiança nem demonstra significância estatística.",
                         "RMSE médio é a média dos RMSE das avaliações; não é o RMSE de todas as previsões reunidas.",
                         "As colunas deployment_seed identificam a semente previamente escolhida, sem nova seleção por resultado."],
               "model_training_performed": False, "evaluation_repeated": False,
               "selection_changed": False, "energy_measured": False}
    (output_dir / "final_test_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                                       encoding="utf-8", newline="\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    experiment = load_experiment(args.experiment)
    output = args.output_dir or experiment.resolve_path(f"experiments/{experiment.config['output_namespace']}/final_test_summary")
    report = summarize_final(experiment, output)
    print(f"Consolidação final: {report['source_evaluations']} avaliações, {report['table_rows']} linhas; sem treinamento ou reavaliação.")
    print(f"Saída: {output}")


if __name__ == "__main__":
    main()
