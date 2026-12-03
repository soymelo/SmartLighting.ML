"""Caracteriza treino e validação sem ajustar modelos ou analisar alvos do teste."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta, timezone
from pathlib import Path
from statistics import fmean, stdev

from smartlighting_ml.experiment import Experiment, dataset_context, load_experiment, validate_dataset
from smartlighting_ml.generate_experiment import plan_generation
from smartlighting_ml.prepare import EXAMPLE_COLUMNS


@dataclass
class CountSummary:
    """Acumuladores pequenos: não retêm as linhas do CSV em memória."""

    windows: int = 0
    activations: int = 0
    squares: int = 0
    previous_sum: int = 0
    previous_squares: int = 0
    products: int = 0
    histogram: Counter = field(default_factory=Counter)

    def add(self, target: int, previous_15m: int) -> None:
        self.windows += 1
        self.activations += target
        self.squares += target * target
        self.previous_sum += previous_15m
        self.previous_squares += previous_15m * previous_15m
        self.products += target * previous_15m
        self.histogram[target] += 1

    def summary(self) -> dict:
        n = self.windows
        mean = self.activations / n if n else None
        variance = max(0.0, self.squares / n - mean * mean) if n else None
        covariance = n * self.products - self.activations * self.previous_sum
        denominator = (n * self.squares - self.activations ** 2) * (n * self.previous_squares - self.previous_sum ** 2)
        quantiles = {}
        for probability, label in ((0.5, "p50"), (0.9, "p90"), (0.95, "p95"), (0.99, "p99")):
            rank, cumulative = math.ceil(probability * n), 0
            quantiles[label] = None
            for value, count in sorted(self.histogram.items()):
                cumulative += count
                if cumulative >= rank:
                    quantiles[label] = value
                    break
        return {
            "window_count": n, "activation_count": self.activations,
            "zero_window_count": self.histogram[0],
            "zero_window_rate": self.histogram[0] / n if n else None,
            "active_window_rate": (n - self.histogram[0]) / n if n else None,
            "mean_count": mean, "population_variance": variance,
            "variance_to_mean": variance / mean if mean else None,
            "lag_15m_correlation": covariance / math.sqrt(denominator) if denominator > 0 else None,
            "max_count": max(self.histogram) if n else None, **quantiles,
        }


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def characterize_dataset(input_dir: Path, experiment: Experiment) -> tuple[dict, dict[str, list[dict]]]:
    """Lê sequencialmente; ignora os alvos do teste antes de convertê-los em números."""
    metadata = json.loads((input_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_dataset(metadata, experiment)
    scenario_id = metadata["scenario_id"]
    zones = sorted({sensor["zone_id"] for sensor in experiment.scenarios[scenario_id]["sensors"]})
    local_tz = timezone(timedelta(hours=metadata["utc_offset_hours"]))
    start = datetime.combine(date.fromisoformat(metadata["start_local"]), time.min, local_tz)
    validation_start = start + timedelta(days=experiment.training_days)
    test_start = start + timedelta(days=experiment.final_refit_days)
    end = start + timedelta(days=metadata["days"])
    dimensions = {"hour": list(range(24)), "weekday": list(range(7)), "zone": zones,
                  "day_type": ["weekday", "weekend"], "previous_30m": ["0", "1", "2", "3+"]}
    totals = {partition: CountSummary() for partition in ("training", "validation")}
    groups = {partition: {name: {value: CountSummary() for value in values}
                          for name, values in dimensions.items()} for partition in totals}
    excluded, count = 0, 0
    with (input_dir / "examples.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or set(reader.fieldnames) != set(EXAMPLE_COLUMNS):
            raise ValueError("Colunas dos exemplos incompatíveis.")
        for row in reader:
            count += 1
            timestamp = datetime.fromisoformat(row["prediction_at_utc"])
            if (timestamp.utcoffset() is None or not start <= timestamp < end
                    or row["scenario_id"] != scenario_id or row["zone_id"] not in zones):
                raise ValueError("Exemplo fora do período ou do cenário informado.")
            if timestamp >= test_start:
                excluded += 1
                continue
            partition = "training" if timestamp < validation_start else "validation"
            local = timestamp.astimezone(local_tz)
            previous_15, previous_30, previous_60, target = (
                int(row[field]) for field in ("previous_15m_count", "previous_30m_count", "previous_60m_count", "next_15m_count")
            )
            if (not 0 <= previous_15 <= previous_30 <= previous_60 or target < 0
                    or int(row["local_hour"]) != local.hour or int(row["local_weekday"]) != local.weekday()):
                raise ValueError("Hora local ou contagens inválidas nos exemplos analisados.")
            totals[partition].add(target, previous_15)
            values = {"hour": local.hour, "weekday": local.weekday(), "zone": row["zone_id"],
                      "day_type": "weekend" if local.weekday() >= 5 else "weekday",
                      "previous_30m": str(previous_30) if previous_30 < 3 else "3+"}
            for dimension, value in values.items():
                groups[partition][dimension][value].add(target, previous_15)
    expected = {"training": (experiment.training_days * 96 - 4) * len(zones),
                "validation": experiment.validation_days * 96 * len(zones)}
    if (count != metadata["example_count"] or any(totals[name].windows != size for name, size in expected.items())
            or excluded != experiment.config["temporal_split"]["final_test_days"] * 96 * len(zones)):
        raise ValueError("A cobertura dos exemplos não corresponde às partições configuradas.")
    identity = {"scenario_id": scenario_id, "seed": metadata["seed"]}
    tables = {name: [] for name in ("partition_summary", *dimensions, "count_distribution")}
    partitions = {}
    for partition, total in totals.items():
        summary = total.summary()
        partitions[partition] = summary
        tables["partition_summary"].append(identity | {"partition": partition} | summary)
        for dimension, values in groups[partition].items():
            for value, accumulator in values.items():
                tables[dimension].append(identity | {"partition": partition, dimension: value} | accumulator.summary())
        for value in range(summary["max_count"] + 1):
            frequency = total.histogram[value]
            tables["count_distribution"].append(identity | {
                "partition": partition, "activation_count_in_window": value,
                "window_count": frequency, "window_share": frequency / total.windows,
            })
    run = dataset_context(input_dir, metadata, experiment) | {
        "partitions": partitions, "excluded_test_examples": excluded,
        "analyzed_start_local": start.date().isoformat(),
        "validation_start_local": validation_start.date().isoformat(),
        "analyzed_end_local_exclusive": test_start.date().isoformat(),
    }
    return run, tables


def _seed_summary(runs: list[dict]) -> list[dict]:
    rows = []
    for scenario in sorted({run["scenario_id"] for run in runs}):
        scenario_runs = [run for run in runs if run["scenario_id"] == scenario]
        for partition in ("training", "validation"):
            for metric in ("mean_count", "zero_window_rate", "active_window_rate", "population_variance", "lag_15m_correlation"):
                values = [run["partitions"][partition][metric] for run in scenario_runs
                          if run["partitions"][partition][metric] is not None]
                rows.append({"scenario_id": scenario, "partition": partition, "metric": metric,
                             "seed_count": len(values), "mean": fmean(values) if values else None,
                             "sample_std": stdev(values) if len(values) > 1 else None,
                             "min": min(values) if values else None, "max": max(values) if values else None})
    return rows


def characterize_experiment(experiment: Experiment, *, output_dir: Path | None = None) -> dict:
    """Exige as seis bases verificadas e publica tabelas pequenas reproduzíveis."""
    plan = plan_generation(experiment)
    output_dir = output_dir or experiment.resolve_path(f"experiments/{experiment.config['output_namespace']}/characterization")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError("O diretório de caracterização deve estar vazio para preservar os resultados.")
    report_path = experiment.resolve_path(plan["report_path"])
    generation_source = report_path.read_bytes()
    generation = json.loads(generation_source)
    expected = {(job["scenario_id"], job["seed"]) for job in plan["jobs"]}
    completed = [(run["scenario_id"], run["seed"]) for run in generation["runs"]]
    if (generation.get("status") != "complete" or generation.get("experiment_config_sha256") != experiment.config_sha256
            or len(completed) != len(expected) or set(completed) != expected):
        raise ValueError("A caracterização exige todas as bases concluídas na mesma configuração.")
    jobs = {(job["scenario_id"], job["seed"]): job for job in plan["jobs"]}
    for run in generation["runs"]:
        job = jobs[(run["scenario_id"], run["seed"])]
        generated, processed = job["generated_dir"], job["processed_dir"]
        expected_files = {f"{generated}/sensor_events.csv", f"{generated}/metadata.json", f"{processed}/windows.csv",
                          f"{processed}/examples.csv", f"{processed}/metadata.json"}
        if run.get("status") != "complete" or set(run.get("files_sha256", {})) != expected_files:
            raise ValueError("Base de geração incompleta ou sem os cinco arquivos identificados.")
        for relative_path, expected_hash in run["files_sha256"].items():
            if _sha256(experiment.resolve_path(relative_path)) != expected_hash:
                raise ValueError(f"Arquivo alterado após a geração: {relative_path}.")
    runs, tables = [], {}
    for job in plan["jobs"]:
        run, run_tables = characterize_dataset(experiment.resolve_path(job["processed_dir"]), experiment)
        if run["scenario_id"] != job["scenario_id"] or run["seed"] != job["seed"]:
            raise ValueError("A identificação da base diverge da execução registrada.")
        runs.append(run)
        for name, rows in run_tables.items():
            tables.setdefault(name, []).extend(rows)
    tables["seed_summary"] = _seed_summary(runs)
    report = {
        "schema_version": 1, "experiment_id": experiment.config["experiment_id"],
        "experiment_config_sha256": experiment.config_sha256, "source": "synthetic",
        "generation_report_sha256": hashlib.sha256(generation_source).hexdigest(),
        "analysis_code_sha256": _sha256(Path(__file__)), "python_version": platform.python_version(),
        "created_at_utc": datetime.now(UTC).isoformat(),
        "analysis_partitions": ["training", "validation"], "final_test_analyzed": False,
        "quantile_method": "nearest_rank", "variance_method": "population",
        "runs": runs, "seed_summary": tables["seed_summary"],
        "notes": [
            "Contagens e proporções referem-se às janelas-alvo dos exemplos; a hora inicial de histórico foi excluída.",
            "Perfis horários e semanais devem ser comparados por média ou proporção, considerando o número de janelas.",
            "Associação com atividade recente e correlação de 15 minutos são descritivas; horário e mistura de zonas podem confundir a relação.",
            "Dispersão marginal combina horários e intensidades distintos; não testa isoladamente a hipótese condicional de Poisson.",
            "As três sementes são repetições do gerador, não três populações reais. Não foi feito teste de significância.",
            "Os alvos do período final não foram convertidos nem usados nos acumuladores desta análise.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    table_hashes = {}
    profile_names = {"hour": "hourly_profile", "weekday": "weekday_profile", "zone": "zone_profile",
                     "day_type": "day_type_profile", "previous_30m": "recent_activity_profile"}
    for name, rows in tables.items():
        path = output_dir / f"{profile_names.get(name, name)}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        table_hashes[path.name] = _sha256(path)
    report["tables_sha256"] = table_hashes
    (output_dir / "dataset_characterization.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n",
    )
    return report


def summarize_expansion(experiment: Experiment, *, output_dir: Path | None = None) -> dict:
    """Consolida volumes históricos e atuais; não compara desempenho de modelos."""
    config = experiment.config
    base = f"experiments/{config['output_namespace']}"
    output_dir = output_dir or experiment.resolve_path(f"{base}/expansion_summary")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError("O diretório de consolidação deve estar vazio para preservar os resultados.")
    paths = {"baseline": experiment.resolve_path(config["baseline_manifest"]),
             "generation": experiment.resolve_path(f"{base}/generation_report.json"),
             "characterization": experiment.resolve_path(f"{base}/characterization/dataset_characterization.json")}
    contents = {name: path.read_bytes() for name, path in paths.items()}
    baseline, generation, characterization = (json.loads(contents[name]) for name in paths)
    if (generation.get("status") != "complete"
            or generation.get("experiment_config_sha256") != experiment.config_sha256
            or characterization.get("experiment_config_sha256") != experiment.config_sha256
            or characterization.get("generation_report_sha256") != hashlib.sha256(contents["generation"]).hexdigest()
            or characterization.get("analysis_partitions") != ["training", "validation"]
            or characterization.get("final_test_analyzed") is not False):
        raise ValueError("Relatórios de geração e caracterização incompatíveis ou incompletos.")
    jobs = plan_generation(experiment)["jobs"]
    expected = {(job["scenario_id"], job["seed"]) for job in jobs}
    for source in (generation, characterization):
        identities = [(run["scenario_id"], run["seed"]) for run in source["runs"]]
        if len(identities) != len(expected) or set(identities) != expected:
            raise ValueError("A consolidação exige as seis execuções previstas nos relatórios.")
    for item in baseline["preserved_files"]:
        if _sha256(experiment.resolve_path(item["snapshot"])) != item["sha256"]:
            raise ValueError(f"Referência histórica alterada: {item['snapshot']}.")
    for filename, digest in characterization["tables_sha256"].items():
        if _sha256(paths["characterization"].parent / filename) != digest:
            raise ValueError(f"Tabela de caracterização alterada: {filename}.")

    per_run, scenario_totals, protocols = [], [], []
    scenario_names = list(experiment.scenarios)
    for scenario_id in scenario_names:
        previous = baseline["scenarios"][scenario_id]
        preserved = paths["baseline"].parent
        raw = json.loads((preserved / f"data/generated/{scenario_id}/metadata.json").read_text(encoding="utf-8"))
        processed = json.loads((preserved / f"data/processed/{scenario_id}/metadata.json").read_text(encoding="utf-8"))
        if (previous["seed"] != raw["seed"] or previous["event_count"] != raw["event_count"]
                or any(previous[field] != processed[field] for field in ("days", "window_count", "example_count"))):
            raise ValueError("As quantidades da referência histórica não correspondem aos metadados preservados.")
        current = [run for run in generation["runs"] if run["scenario_id"] == scenario_id]
        zones = len({sensor["zone_id"] for sensor in experiment.scenarios[scenario_id]["sensors"]})
        for run in current:
            if run["status"] != "complete" or run["scenario_sha256"] != previous["scenario_sha256"]:
                raise ValueError("As hipóteses dos cenários mudaram ou uma execução está incompleta.")
            described = next(item for item in characterization["runs"]
                             if (item["scenario_id"], item["seed"]) == (scenario_id, run["seed"]))
            if any(described[field] != run[field] for field in ("input_examples_sha256", "input_metadata_sha256")):
                raise ValueError("A caracterização não corresponde às bases registradas na geração.")
            row = {"scenario_id": scenario_id, "baseline_seed": previous["seed"], "current_seed": run["seed"],
                   "baseline_days": previous["days"], "current_days": run["days"]}
            for metric in ("event_count", "window_count", "example_count"):
                before, after = previous[metric], run[metric]
                row.update({f"baseline_{metric}": before, f"current_{metric}": after,
                            f"{metric}_increase": after - before, f"{metric}_ratio": after / before})
            row["baseline_events_per_day"] = previous["event_count"] / previous["days"]
            row["current_events_per_day"] = run["event_count"] / run["days"]
            per_run.append(row)
        aggregate = {"scenario_id": scenario_id, "baseline_runs": 1, "current_runs": len(current),
                     "baseline_days_per_run": previous["days"], "current_days_per_run": config["generation"]["days"]}
        for metric in ("event_count", "window_count", "example_count"):
            before, after = previous[metric], sum(run[metric] for run in current)
            aggregate.update({f"baseline_{metric}": before, f"current_{metric}": after,
                              f"{metric}_ratio": after / before})
        scenario_totals.append(aggregate)
        old_train, old_validation = previous["initial_training_days"], previous["validation_days"]
        old_test = previous["final_test_days_reserved_in_selection"]
        protocols.append({"scenario_id": scenario_id, "version": "baseline", "runs": 1,
                          "days_per_run": previous["days"], "initial_training_days": old_train,
                          "validation_days": old_validation, "final_refit_days": previous["final_refit_days"],
                          "final_test_days": old_test, "training_examples_per_run": (old_train * 96 - 4) * zones,
                          "validation_examples_per_run": old_validation * 96 * zones,
                          "final_refit_examples_per_run": (previous["final_refit_days"] * 96 - 4) * zones,
                          "final_test_examples_per_run": old_test * 96 * zones,
                          "final_test_status": "reserved_without_preserved_metrics_for_final_weights"})
        protocols.append({"scenario_id": scenario_id, "version": "current", "runs": len(current),
                          "days_per_run": config["generation"]["days"], "initial_training_days": experiment.training_days,
                          "validation_days": experiment.validation_days, "final_refit_days": experiment.final_refit_days,
                          "final_test_days": config["temporal_split"]["final_test_days"],
                          "training_examples_per_run": current[0]["partition_examples"]["training"],
                          "validation_examples_per_run": current[0]["partition_examples"]["validation"],
                          "final_refit_examples_per_run": sum(current[0]["partition_examples"][name] for name in ("training", "validation")),
                          "final_test_examples_per_run": current[0]["partition_examples"]["final_test"],
                          "final_test_status": "reserved_for_separate_evaluation"})
    totals = {"baseline_runs": len(scenario_names), "current_runs": len(generation["runs"])}
    for metric in ("event_count", "window_count", "example_count"):
        before = sum(baseline["scenarios"][scenario][metric] for scenario in scenario_names)
        after = sum(run[metric] for run in generation["runs"])
        totals.update({f"baseline_{metric}": before, f"current_{metric}": after,
                       f"{metric}_increase": after - before, f"{metric}_ratio": after / before})
    report = {
        "schema_version": 1, "experiment_id": config["experiment_id"], "source": "synthetic",
        "experiment_config_sha256": experiment.config_sha256, "summary_code_sha256": _sha256(Path(__file__)),
        "created_at_utc": datetime.now(UTC).isoformat(),
        "source_reports_sha256": {name: hashlib.sha256(content).hexdigest() for name, content in contents.items()},
        "totals": totals, "per_run": per_run, "scenario_totals": scenario_totals, "temporal_protocol": protocols,
        "characterization_summary": characterization["seed_summary"],
        "scenario_assumptions_unchanged": True, "model_training_performed": False,
        "performance_gain_established": False, "final_test_evaluated_by_this_step": False,
        "limitations": [
            "A comparação de volume usa as bases geradas completas; a caracterização comportamental continua restrita a treino e validação.",
            "A referência tem uma semente por cenário; a base atual tem três. A razão agregada inclui duração maior e mais repetições.",
            "As razões por execução estão na tabela per_run; repetições não representam novos ambientes reais.",
            "Os períodos de calendário e validação mudaram. As métricas históricas não são comparáveis diretamente às de uma nova avaliação.",
            "Mais dias não acrescentam sazonalidade ou condições reais ausentes do gerador, cujas hipóteses foram mantidas.",
            "Não há demonstração de melhora preditiva, generalização real ou economia elétrica nesta consolidação.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    report["tables_sha256"] = {}
    for name, rows in (("per_run_comparison", per_run), ("scenario_totals", scenario_totals), ("temporal_protocol", protocols)):
        path = output_dir / f"{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        report["tables_sha256"][path.name] = _sha256(path)
    (output_dir / "expansion_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--summarize-expansion", action="store_true")
    args = parser.parse_args()
    experiment = load_experiment(args.experiment)
    if args.summarize_expansion:
        report = summarize_expansion(experiment, output_dir=args.output_dir)
        print(f"Ampliação consolidada: {report['totals']['baseline_example_count']} -> {report['totals']['current_example_count']} exemplos; sem comparação preditiva.")
        return
    report = characterize_experiment(experiment, output_dir=args.output_dir)
    print(f"Caracterização concluída: {len(report['runs'])} bases; treino e validação; teste final excluído.")


if __name__ == "__main__":
    main()
