"""Lê o protocolo experimental e confere a identidade de suas entradas e bases."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from smartlighting_ml.generate import WINDOW_MINUTES, load_scenario, scenario_fingerprint


@dataclass(frozen=True)
class Experiment:
    """Configuração carregada, arquivos resolvidos e cenários já verificados."""

    config: dict
    project_root: Path
    config_sha256: str
    scenarios: dict[str, dict]

    @property
    def training_days(self) -> int:
        return self.config["temporal_split"]["initial_training_days"]

    @property
    def validation_days(self) -> int:
        return self.config["temporal_split"]["validation_days"]

    @property
    def final_refit_days(self) -> int:
        return self.training_days + self.validation_days

    def resolve_path(self, relative_path: str) -> Path:
        """Interpreta os caminhos em relação ao projeto, nunca ao diretório atual."""
        return (self.project_root / relative_path).resolve()


def _section(config: dict, name: str) -> dict:
    value = config.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"{name} deve ser um objeto JSON.")
    return value


def _positive_int(value: object) -> bool:
    return type(value) is int and value > 0


def _number(value: object, minimum: float, *, inclusive: bool = True) -> bool:
    return (type(value) in (int, float) and math.isfinite(value)
            and (value >= minimum if inclusive else value > minimum))


def _string_list(value: object) -> bool:
    return (isinstance(value, list) and bool(value)
            and all(isinstance(item, str) and item.strip() for item in value)
            and len(set(value)) == len(value))


def load_experiment(path: Path, *, project_root: Path | None = None) -> Experiment:
    """Valida o protocolo v1 e seus hashes; não gera dados nem executa modelos."""
    path = path.resolve()
    source = path.read_bytes()
    config = json.loads(source)
    if not isinstance(config, dict) or type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        raise ValueError("Formato de experimento incompatível; use schema_version 1.")
    for field in ("experiment_id", "output_namespace"):
        if not isinstance(config.get(field), str) or not config[field].strip():
            raise ValueError(f"{field} deve ser uma identificação não vazia.")
    if config.get("source") != "synthetic":
        raise ValueError("O experimento deve declarar source synthetic.")

    generation = _section(config, "generation")
    if not _positive_int(generation.get("days")):
        raise ValueError("generation.days deve ser um inteiro positivo.")
    try:
        start = date.fromisoformat(generation["start_local"])
        if start.isoformat() != generation["start_local"]:
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise ValueError("generation.start_local deve ser uma data YYYY-MM-DD.") from None
    seeds = generation.get("seeds")
    if (not isinstance(seeds, list) or not seeds or any(type(seed) is not int for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("generation.seeds deve conter sementes inteiras distintas.")
    paths = generation.get("scenario_paths")
    if not _string_list(paths):
        raise ValueError("generation.scenario_paths deve conter caminhos distintos.")

    split = _section(config, "temporal_split")
    durations = [split.get(name) for name in ("initial_training_days", "validation_days", "final_test_days")]
    if any(not _positive_int(days) for days in durations) or sum(durations) != generation["days"]:
        raise ValueError("A soma dos períodos positivos deve corresponder a generation.days.")
    if (split.get("method") != "chronological_by_local_day"
            or split.get("final_refit") != "initial_training_plus_validation"
            or split.get("past_history_across_boundaries") != "allowed_without_future_targets"):
        raise ValueError("Protocolo de divisão temporal incompatível.")

    curve = _section(config, "learning_curve")
    sizes = curve.get("training_days")
    if (not isinstance(sizes, list) or not sizes
            or any(not _positive_int(days) or days > durations[0] for days in sizes)
            or sizes != sorted(set(sizes))
            or curve.get("alignment") != "all_training_periods_end_at_validation_start"
            or curve.get("evaluation_partition") != "validation"):
        raise ValueError("Curva de aprendizado deve usar durações crescentes dentro do treino e avaliar na validação.")

    model = _section(config, "model")
    regressor = _section(model, "regressor")
    if (model.get("model_type") != "poisson_regression_general_v1"
            or model.get("history_minutes") != [30]
            or any(type(value) is not int for value in model["history_minutes"])
            or model.get("include_zone_identity") is not False
            or model.get("score_clip") != {"min": -10.0, "max": 5.0}
            or not _number(regressor.get("alpha"), 0)
            or not _positive_int(regressor.get("max_iter"))
            or not _number(regressor.get("tol"), 0, inclusive=False)):
        raise ValueError("Configuração incompatível com o modelo geral de Poisson de 30 minutos.")

    root = project_root.resolve() if project_root is not None else path.parent.parent
    file_paths = [*paths, config.get("policy_path"), config.get("topology_path")]
    if any(not isinstance(item, str) or not item.strip() for item in file_paths):
        raise ValueError("Os caminhos de política e topologia são obrigatórios.")
    hashes = _section(config, "frozen_inputs_sha256")
    if set(hashes) != set(file_paths):
        raise ValueError("frozen_inputs_sha256 deve identificar todos os cenários, a política e a topologia.")
    for relative_path in file_paths:
        input_path = root / relative_path
        if not input_path.is_file():
            raise ValueError(f"Entrada do experimento não encontrada: {relative_path}.")
        if hashlib.sha256(input_path.read_bytes()).hexdigest() != hashes[relative_path]:
            raise ValueError(f"Hash divergente para a entrada: {relative_path}.")
    scenarios = {}
    for relative_path in paths:
        scenario = load_scenario(root / relative_path)
        if scenario["scenario_id"] in scenarios:
            raise ValueError("Os arquivos devem declarar scenario_id distintos.")
        scenarios[scenario["scenario_id"]] = scenario
    if len({scenario["utc_offset_hours"] for scenario in scenarios.values()}) != 1:
        raise ValueError("Os cenários devem compartilhar o fuso local para a comparação temporal.")

    selection = _section(config, "selection")
    for field in ("candidate_training_scenarios", "evaluation_scenarios"):
        selected = selection.get(field)
        if not _string_list(selected) or not set(selected) <= set(scenarios):
            raise ValueError(f"selection.{field} contém cenário desconhecido ou repetido.")
    if (type(selection.get("candidate_training_days")) is not int
            or selection["candidate_training_days"] != durations[0]
            or selection.get("partition") != "validation"
            or selection.get("primary_metric") != "brier"
            or selection.get("aggregation") != "equal_weight_mean_across_evaluation_scenarios_and_seeds"
            or selection.get("direction") != "minimize"
            or selection.get("exact_tie_breakers") != ["mean_mae", "candidate_order"]
            or type(selection.get("deployment_seed")) is not int
            or selection["deployment_seed"] not in seeds
            or selection.get("select_seed_by_score") is not False):
        raise ValueError("Protocolo de seleção incompatível com treino, sementes ou validação.")
    evaluation = _section(config, "evaluation")
    if (evaluation.get("final_test_used_for_selection") is not False
            or evaluation.get("final_test_requires_frozen_model_and_policy") is not True):
        raise ValueError("O teste final deve permanecer fora da seleção e usar pesos e política congelados.")
    if (not _string_list(evaluation.get("baselines"))
            or not set(evaluation["baselines"]) <= {"zero", "ultima_janela", "zona_hora"}
            or evaluation.get("forecast_metrics") != ["brier", "mae", "rmse"]):
        raise ValueError("Métricas ou referências de avaliação não suportadas pelo protocolo.")
    return Experiment(config, root, hashlib.sha256(source).hexdigest(), scenarios)


def validate_dataset(metadata: dict, experiment: Experiment) -> None:
    """Rejeita bases que não pertencem ao cenário, à semente ou ao período definido."""
    scenario = experiment.scenarios.get(metadata.get("scenario_id"))
    generation = experiment.config["generation"]
    if scenario is None:
        raise ValueError("Cenário da base não pertence ao experimento.")
    if type(metadata.get("seed")) is not int or metadata["seed"] not in generation["seeds"]:
        raise ValueError("Semente ausente ou não prevista no experimento; prepare novamente a base se necessário.")
    if (metadata.get("source") != "synthetic"
            or type(metadata.get("days")) is not int or metadata["days"] != generation["days"]
            or metadata.get("start_local") != generation["start_local"]
            or type(metadata.get("utc_offset_hours")) is not int
            or metadata["utc_offset_hours"] != scenario["utc_offset_hours"]
            or type(metadata.get("window_minutes")) is not int
            or metadata["window_minutes"] != WINDOW_MINUTES
            or metadata.get("scenario_sha256") != scenario_fingerprint(scenario)):
        raise ValueError("Origem, período, fuso, janela ou parâmetros da base não conferem com o experimento.")


def experiment_context(metadata: dict, experiment: Experiment) -> dict:
    """Identificação serializável para acompanhar futuros modelos e relatórios."""
    validate_dataset(metadata, experiment)
    return {
        "experiment_id": experiment.config["experiment_id"],
        "experiment_config_sha256": experiment.config_sha256,
        "scenario_id": metadata["scenario_id"],
        "scenario_sha256": metadata["scenario_sha256"],
        "seed": metadata["seed"],
        "start_local": metadata["start_local"],
        "days": metadata["days"],
        "initial_training_days": experiment.training_days,
        "validation_days": experiment.validation_days,
        "final_refit_days": experiment.final_refit_days,
        "final_test_days": experiment.config["temporal_split"]["final_test_days"],
    }


def dataset_context(input_dir: Path, metadata: dict, experiment: Experiment) -> dict:
    """Vincula a identificação experimental aos arquivos efetivamente carregados."""
    return experiment_context(metadata, experiment) | {
        "input_metadata_sha256": hashlib.sha256((input_dir / "metadata.json").read_bytes()).hexdigest(),
        "input_examples_sha256": hashlib.sha256((input_dir / "examples.csv").read_bytes()).hexdigest(),
    }


def validate_training_artifact(
    artifact: dict, report: dict, model_sha256: str, experiment: Experiment, *, phase: str,
) -> None:
    """Confere a fase e a correspondência entre pesos, relatório e protocolo."""
    if phase not in ("selection", "final_refit"):
        raise ValueError("Fase de treinamento não suportada.")
    config = experiment.config
    scenario = experiment.scenarios.get(artifact.get("scenario_id"))
    training_days = experiment.training_days if phase == "selection" else experiment.final_refit_days
    start = date.fromisoformat(config["generation"]["start_local"])
    if (scenario is None or artifact.get("scenario_id") not in config["selection"]["candidate_training_scenarios"]
            or artifact.get("phase") != phase or report.get("phase") != phase):
        raise ValueError("Modelo de fase ou cenário incompatível com esta avaliação.")
    expected = {
        "experiment_id": config["experiment_id"], "experiment_config_sha256": experiment.config_sha256,
        "scenario_sha256": scenario_fingerprint(scenario),
        "start_local": start.isoformat(), "days": config["generation"]["days"],
        "initial_training_days": experiment.training_days, "validation_days": experiment.validation_days,
        "final_refit_days": experiment.final_refit_days,
        "final_test_days": config["temporal_split"]["final_test_days"],
        "training_days": training_days, "training_start_local": start.isoformat(),
        "training_end_local_exclusive": (start + timedelta(days=training_days)).isoformat(),
        "model_scope": "general_without_zone_identity", "history_minutes": config["model"]["history_minutes"],
        "regressor": config["model"]["regressor"], "final_test_used": False, "holdout_used": False,
    }
    if (any(artifact.get(key) != value or report.get(key) != value for key, value in expected.items())
            or artifact.get("final_test_used") is not False or report.get("final_test_used") is not False
            or artifact.get("holdout_used") is not False or report.get("holdout_used") is not False
            or report.get("model_file_sha256") != model_sha256
            or artifact.get("data_source") != "synthetic" or report.get("source") != "synthetic"
            or artifact.get("model_type") != config["model"]["model_type"]
            or type(artifact.get("seed")) is not int or artifact["seed"] not in config["generation"]["seeds"]):
        raise ValueError("Pesos, relatório de treinamento e configuração não correspondem.")
    for field in ("scenario_id", "seed", "input_metadata_sha256", "input_examples_sha256", "selection_report_sha256"):
        if artifact.get(field) != report.get(field):
            raise ValueError("A identificação do modelo diverge do relatório de treinamento.")
    if phase == "selection" and artifact.get("selection_report_sha256") is not None:
        raise ValueError("O candidato de seleção não deve declarar reajuste final.")
    if phase == "final_refit" and (report.get("validation") is not None
                                  or not isinstance(artifact.get("selection_report_sha256"), str)):
        raise ValueError("Reajuste final sem identificação da seleção ou com reavaliação da validação.")


def frozen_input_path(experiment: Experiment, field: str) -> Path:
    """Reconfere uma entrada congelada no momento em que será utilizada."""
    relative_path = experiment.config[field]
    path = experiment.resolve_path(relative_path)
    expected = experiment.config["frozen_inputs_sha256"][relative_path]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Entrada congelada alterada: {relative_path}.")
    return path
