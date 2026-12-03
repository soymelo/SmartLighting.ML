"""Coordena geração, preparação e verificação sem treinar ou avaliar modelos."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
import subprocess
import tempfile
from collections import Counter, deque
from datetime import UTC, date, datetime, time, timedelta, timezone
from pathlib import Path
from time import perf_counter
from typing import Callable

from smartlighting_ml.experiment import Experiment, dataset_context, load_experiment, validate_dataset
from smartlighting_ml.generate import WINDOW_MINUTES, write_dataset as generate_dataset
from smartlighting_ml.prepare import (
    EXAMPLE_COLUMNS, WINDOW_COLUMNS, read_events, write_dataset as prepare_dataset,
)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def plan_generation(
    experiment: Experiment, *, scenarios: list[str] | None = None, seeds: list[int] | None = None,
) -> dict:
    """Monta o plano de saídas, inclusive de uma execução parcial, sem criar arquivos."""
    config = experiment.config
    chosen_scenarios = list(experiment.scenarios) if scenarios is None else scenarios
    chosen_seeds = config["generation"]["seeds"] if seeds is None else seeds
    if (not chosen_scenarios or any(not isinstance(item, str) or item not in experiment.scenarios for item in chosen_scenarios)
            or len(set(chosen_scenarios)) != len(chosen_scenarios)):
        raise ValueError("Informe cenários distintos e previstos no experimento.")
    if (not chosen_seeds or any(type(seed) is not int or seed not in config["generation"]["seeds"] for seed in chosen_seeds)
            or len(set(chosen_seeds)) != len(chosen_seeds)):
        raise ValueError("Informe sementes inteiras distintas e previstas no experimento.")
    namespace = config["output_namespace"]
    if any(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) is None
           for name in [namespace, *chosen_scenarios]):
        raise ValueError("Namespace e cenários devem ser nomes simples, sem separadores de caminho.")
    return {
        "experiment_id": config["experiment_id"], "experiment_config_sha256": experiment.config_sha256,
        "days": config["generation"]["days"],
        "report_path": f"experiments/{namespace}/generation_report.json",
        "jobs": [
            {"scenario_id": scenario, "seed": seed,
             "generated_dir": f"data/generated/{namespace}/{scenario}/seed_{seed}",
             "processed_dir": f"data/processed/{namespace}/{scenario}/seed_{seed}"}
            for scenario in experiment.scenarios if scenario in chosen_scenarios
            for seed in config["generation"]["seeds"] if seed in chosen_seeds
        ],
    }


def _next_row(reader, label: str) -> dict:
    row = next(reader, None)
    if row is None:
        raise ValueError(f"Linhas ausentes em {label}.")
    return row


def verify_generated_dataset(job: dict, experiment: Experiment) -> dict:
    """Confere os CSVs por leitura sequencial, inclusive zeros e histórico dos exemplos."""
    generated = experiment.resolve_path(job["generated_dir"])
    processed = experiment.resolve_path(job["processed_dir"])
    raw = json.loads((generated / "metadata.json").read_text(encoding="utf-8"))
    metadata = json.loads((processed / "metadata.json").read_text(encoding="utf-8"))
    validate_dataset(metadata, experiment)
    if metadata["scenario_id"] != job["scenario_id"] or metadata["seed"] != job["seed"]:
        raise ValueError("Cenário ou semente dos arquivos diverge da execução solicitada.")
    scenario = experiment.scenarios[job["scenario_id"]]
    fields = ("source", "scenario_id", "scenario_sha256", "seed", "start_local", "days", "utc_offset_hours", "event_count")
    if (any(raw.get(field) != metadata.get(field) for field in fields)
            or raw.get("sensor_count") != len(scenario["sensors"])):
        raise ValueError("Metadados gerados e processados não correspondem.")
    local_tz = timezone(timedelta(hours=metadata["utc_offset_hours"]))
    start = datetime.combine(date.fromisoformat(metadata["start_local"]), time.min, local_tz).astimezone(UTC)
    step = timedelta(minutes=WINDOW_MINUTES)
    per_zone = metadata["days"] * 24 * 60 // WINDOW_MINUTES
    zones = sorted({sensor["zone_id"] for sensor in scenario["sensors"]})
    events = read_events(generated / "sensor_events.csv", scenario, raw)
    bins = Counter((zone, (timestamp - start) // step) for zone, timestamp in events)
    del events
    zeros = 0
    partitions = {"training": 0, "validation": 0, "final_test": 0}
    with (processed / "windows.csv").open(encoding="utf-8", newline="") as windows_stream:
        with (processed / "examples.csv").open(encoding="utf-8", newline="") as examples_stream:
            windows, examples = csv.DictReader(windows_stream), csv.DictReader(examples_stream)
            if (windows.fieldnames is None or set(windows.fieldnames) != set(WINDOW_COLUMNS)
                    or examples.fieldnames is None or set(examples.fieldnames) != set(EXAMPLE_COLUMNS)):
                raise ValueError("Colunas de janelas ou exemplos incompatíveis.")
            for zone in zones:
                history = deque(maxlen=4)
                for index in range(per_zone):
                    timestamp = start + index * step
                    row = _next_row(windows, "windows.csv")
                    count = bins.get((zone, index), 0)
                    if (row["scenario_id"] != job["scenario_id"] or row["zone_id"] != zone
                            or datetime.fromisoformat(row["window_start_utc"]) != timestamp
                            or int(row["activation_count"]) != count):
                        raise ValueError("Janela fora de ordem, com lacuna ou contagem divergente dos eventos.")
                    zeros += count == 0
                    if index >= 4:
                        example = _next_row(examples, "examples.csv")
                        local = timestamp.astimezone(local_tz)
                        expected = {
                            "local_hour": local.hour, "local_weekday": local.weekday(),
                            "previous_15m_count": history[-1],
                            "previous_30m_count": sum(list(history)[-2:]),
                            "previous_60m_count": sum(history), "next_15m_count": count,
                        }
                        if (example["scenario_id"] != job["scenario_id"] or example["zone_id"] != zone
                                or datetime.fromisoformat(example["prediction_at_utc"]) != timestamp
                                or any(int(example[field]) != value for field, value in expected.items())):
                            raise ValueError("Exemplo com horário, histórico ou alvo divergente das janelas.")
                        partition = ("training" if index < experiment.training_days * 96 else
                                     "validation" if index < experiment.final_refit_days * 96 else "final_test")
                        partitions[partition] += 1
                    history.append(count)
            if next(windows, None) is not None or next(examples, None) is not None:
                raise ValueError("Há linhas extras nos CSVs processados.")
    expected_counts = {"window_count": per_zone * len(zones), "zero_window_count": zeros,
                       "example_count": (per_zone - 4) * len(zones)}
    if any(metadata.get(field) != value for field, value in expected_counts.items()):
        raise ValueError("As quantidades processadas não conferem com os CSVs.")
    files = [generated / "sensor_events.csv", generated / "metadata.json", processed / "windows.csv",
             processed / "examples.csv", processed / "metadata.json"]
    return dataset_context(processed, metadata, experiment) | expected_counts | {
        "event_count": metadata["event_count"], "partition_examples": partitions,
        "files_sha256": {path.relative_to(experiment.project_root).as_posix(): _sha256(path) for path in files},
    }


def _code_context() -> dict:
    source = Path(__file__).resolve().parent
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, stderr=subprocess.DEVNULL, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=source, stderr=subprocess.DEVNULL))
    except (OSError, subprocess.CalledProcessError):
        head, dirty = None, None
    return {
        "git_head": head, "working_tree_dirty": dirty, "python_version": platform.python_version(),
        "files_sha256": {name: _sha256(source / name)
                         for name in ("generate.py", "prepare.py", "experiment.py", "generate_experiment.py")},
    }


def _write_report(path: Path, report: dict) -> None:
    """Publica cada atualização completa sem deixar um JSON escrito pela metade."""
    report["updated_at_utc"] = datetime.now(UTC).isoformat()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                                     prefix="generation_report_", suffix=".tmp", delete=False) as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
        temporary_path = Path(stream.name)
    temporary_path.replace(path)


def generate_experiment(
    experiment: Experiment, *, scenarios: list[str] | None = None, seeds: list[int] | None = None,
    resume: bool = False, progress: Callable[[str], None] | None = None,
) -> dict:
    """Executa somente o plano solicitado e retoma apenas bases completas e verificadas."""
    plan = plan_generation(experiment, scenarios=scenarios, seeds=seeds)
    report_path = experiment.resolve_path(plan["report_path"])
    code = _code_context()
    for relative_path, expected in experiment.config["frozen_inputs_sha256"].items():
        if _sha256(experiment.resolve_path(relative_path)) != expected:
            raise ValueError(f"Entrada congelada alterada: {relative_path}.")
    if report_path.exists():
        if not resume:
            raise ValueError("Já existe relatório de geração; use --resume para conferir e retomar.")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if (report.get("experiment_config_sha256") != experiment.config_sha256
                or report.get("code", {}).get("files_sha256") != code["files_sha256"]
                or report.get("code", {}).get("python_version") != code["python_version"]):
            raise ValueError("Configuração, código ou Python divergente da geração anterior.")
    else:
        if resume:
            raise ValueError("Não há relatório anterior para retomar; execute sem --resume.")
        report = {"schema_version": 1, "experiment_id": plan["experiment_id"],
                  "experiment_config_sha256": experiment.config_sha256, "source": "synthetic",
                  "created_at_utc": datetime.now(UTC).isoformat(), "code": code, "runs": []}
    runs = {(run["scenario_id"], run["seed"]): run for run in report["runs"]}
    reused = set()
    # Confere todos os destinos solicitados antes de gerar qualquer arquivo.
    for job in plan["jobs"]:
        key = (job["scenario_id"], job["seed"])
        exists = any(experiment.resolve_path(job[field]).exists() for field in ("generated_dir", "processed_dir"))
        if exists or key in runs:
            prior = runs.get(key, {})
            if not resume or prior.get("status") != "complete":
                raise ValueError(f"Base existente ou incompleta em {key}; os arquivos foram preservados.")
            checked = verify_generated_dataset(job, experiment)
            if checked["files_sha256"] != prior.get("files_sha256"):
                raise ValueError(f"Arquivos alterados desde a geração registrada em {key}.")
            reused.add(key)
    expected_jobs = plan_generation(experiment)["jobs"]
    report.update(requested_jobs=plan["jobs"], expected_run_count=len(expected_jobs), status="running",
                  reused_runs=[{"scenario_id": scenario, "seed": seed} for scenario, seed in sorted(reused)])
    _write_report(report_path, report)
    for job in plan["jobs"]:
        key = (job["scenario_id"], job["seed"])
        if key in reused:
            if progress:
                progress(f"Reutilizada e conferida: {key[0]} / semente {key[1]}.")
            continue
        run = job | {"status": "running", "stage": "generation"}
        report["runs"].append(run)
        started = perf_counter()
        try:
            _write_report(report_path, report)
            generated = experiment.resolve_path(job["generated_dir"])
            processed = experiment.resolve_path(job["processed_dir"])
            generated.mkdir(parents=True, exist_ok=False)
            processed.mkdir(parents=True, exist_ok=False)
            if progress:
                progress(f"Gerando: {key[0]} / semente {key[1]}.")
            scenario = experiment.scenarios[key[0]]
            generation = experiment.config["generation"]
            generate_dataset(scenario, date.fromisoformat(generation["start_local"]), generation["days"], key[1], generated)
            run["stage"] = "preparation"
            _write_report(report_path, report)
            if progress:
                progress(f"Preparando: {key[0]} / semente {key[1]}.")
            prepare_dataset(scenario, generated, processed)
            run["stage"] = "verification"
            _write_report(report_path, report)
            if progress:
                progress(f"Verificando: {key[0]} / semente {key[1]}.")
            run.update(verify_generated_dataset(job, experiment))
            run.update(status="complete", stage="complete", elapsed_seconds=perf_counter() - started)
            _write_report(report_path, report)
        except (Exception, KeyboardInterrupt) as error:
            run.update(status="failed", error=f"{type(error).__name__}: {error}", elapsed_seconds=perf_counter() - started)
            report["status"] = "failed"
            _write_report(report_path, report)
            raise RuntimeError(f"Falha em {key[0]} / semente {key[1]}, etapa {run['stage']}: {error}") from error
    completed = {(run["scenario_id"], run["seed"]) for run in report["runs"] if run["status"] == "complete"}
    report["status"] = "complete" if completed == {(job["scenario_id"], job["seed"]) for job in expected_jobs} else "partial"
    _write_report(report_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--scenario", action="append")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    experiment = load_experiment(args.experiment)
    if args.plan:
        print(json.dumps(plan_generation(experiment, scenarios=args.scenario, seeds=args.seed), indent=2, ensure_ascii=False))
        return
    report = generate_experiment(experiment, scenarios=args.scenario, seeds=args.seed, resume=args.resume,
                                 progress=lambda message: print(message, flush=True))
    path = plan_generation(experiment)["report_path"]
    print(f"Geração {report['status']}; relatório: {experiment.resolve_path(path)}")


if __name__ == "__main__":
    main()
