"""Consolida a comparação existente sem retreinar modelos ou abrir as bases."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean, stdev

from smartlighting_ml.compare_models import validate_selection_report
from smartlighting_ml.experiment import Experiment, load_experiment


METRICS = ("brier", "mae", "rmse")
LABELS = {"development": "Poisson: regular", "persistent_activity": "Poisson: persistente",
          "zero": "Sempre zero", "zona_hora": "Média por zona e hora", "ultima_janela": "Última janela"}
COLORS = {"development": "#0072B2", "persistent_activity": "#D55E00", "zero": "#777777",
          "zona_hora": "#009E73", "ultima_janela": "#CC79A7"}


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _statistics(rows: list[dict], fields: tuple[str, ...]) -> dict:
    return {key: value for field in fields for key, value in (
        (f"{field}_mean", fmean(row[field] for row in rows)),
        (f"{field}_sample_std", stdev(row[field] for row in rows) if len(rows) > 1 else None),
    )}


def consolidate(report: dict, experiment: Experiment) -> dict[str, list[dict]]:
    """Agrega cenários dentro da semente antes de medir a variação entre sementes."""
    validate_selection_report(report, experiment)
    config = experiment.config
    sizes = sorted(set(config["learning_curve"]["training_days"] + [experiment.training_days]))
    candidates = config["selection"]["candidate_training_scenarios"]
    scenarios = config["selection"]["evaluation_scenarios"]
    seeds = config["generation"]["seeds"]
    methods = candidates + config["evaluation"]["baselines"]
    if report.get("learning_curve_included") is not True:
        raise ValueError("O relatório precisa conter a curva de aprendizado completa.")
    cells, observed_activity = {}, {}
    for collection, is_model in ((report["results"], True), (report["baseline_results"], False)):
        expected_methods = candidates if is_model else config["evaluation"]["baselines"]
        expected = {(days, method, scenario, seed) for days in sizes for method in expected_methods
                    for scenario in scenarios for seed in seeds}
        seen = set()
        for row in collection:
            method = row["trained_on"] if is_model else row["baseline"]
            key = (row["training_days"], method, row["evaluated_on"], row["seed"])
            if key not in expected or key in seen:
                raise ValueError("Célula inesperada ou duplicada na curva de aprendizado.")
            seen.add(key)
            zones = {sensor["zone_id"] for sensor in experiment.scenarios[row["evaluated_on"]]["sensors"]}
            count = experiment.validation_days * 96 * len(zones)
            if row["validation_examples"] != count:
                raise ValueError("Quantidade de exemplos de validação incompatível.")
            metrics = row["metrics"]
            if (any(type(metrics.get(name)) not in (float, int) or not math.isfinite(metrics[name])
                    or metrics[name] < 0 for name in METRICS) or metrics["brier"] > 1):
                raise ValueError("Métrica inválida na curva de aprendizado.")
            cells[key] = metrics
            if not is_model:
                continue
            levels = row["levels"]
            if set(levels) != {"low", "standard", "high"}:
                raise ValueError("Níveis de PWM incompletos.")
            for level in levels.values():
                if (any(type(level[field]) is not int for field in ("windows", "active_windows"))
                        or not 0 <= level["active_windows"] <= level["windows"]):
                    raise ValueError("Contagens inválidas nos níveis de PWM.")
            if sum(level["windows"] for level in levels.values()) != count:
                raise ValueError("Os níveis de PWM não cobrem a validação.")
            mean_pwm = sum(levels[name]["windows"] * report["policy"]["pwm"][name] for name in levels) / count
            if not math.isclose(row["mean_zone_pwm"], mean_pwm, abs_tol=1e-12):
                raise ValueError("PWM médio diverge das contagens de decisões.")
            activity_key = (row["evaluated_on"], row["seed"])
            active = sum(level["active_windows"] for level in levels.values())
            if observed_activity.setdefault(activity_key, active) != active:
                raise ValueError("A atividade observada mudou entre avaliações da mesma validação.")
        if seen != expected:
            raise ValueError("A curva de aprendizado contém células ausentes.")
    summary = []
    for days in sizes:
        for method in methods:
            seed_rows = [{name: fmean(cells[(days, method, scenario, seed)][name] for scenario in scenarios)
                          for name in METRICS} for seed in seeds]
            summary.append({"training_days": days, "method": method, "seeds": len(seeds),
                            "evaluation_scenarios": len(scenarios), **_statistics(seed_rows, METRICS)})
    return {"metrics_summary": summary}


def _plot(tables: dict, experiment: Experiment, output_dir: Path) -> list[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError('Instale a dependência opcional: pip install -e ".[reports]"') from error
    candidates = experiment.config["selection"]["candidate_training_scenarios"]
    methods = candidates + experiment.config["evaluation"]["baselines"]
    sizes = sorted({row["training_days"] for row in tables["metrics_summary"]})
    paths = []

    def save(fig, name, note):
        fig.text(0.02, 0.02, note, fontsize=8)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        for extension in ("png", "svg"):
            path = output_dir / f"{name}.{extension}"
            fig.savefig(path, dpi=170, facecolor="white")
            paths.append(path)
        plt.close(fig)

    def curves(ax, rows, metric, selected_methods):
        for method in selected_methods:
            values = sorted((row for row in rows if row["method"] == method), key=lambda row: row["training_days"])
            ax.errorbar([row["training_days"] for row in values], [row[f"{metric}_mean"] for row in values],
                        yerr=[row[f"{metric}_sample_std"] or 0 for row in values], marker="o", capsize=3,
                        label=LABELS.get(method, method), color=COLORS.get(method))
        ax.set_xticks(sizes)
        ax.set_xlabel("Histórico de treino (dias)")
        ax.set_ylabel(f"{metric.upper()} — menor é melhor")
        ax.grid(alpha=0.25)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    curves(axes[0], tables["metrics_summary"], "brier", methods)
    curves(axes[1], tables["metrics_summary"], "brier", candidates + ["zona_hora"])
    axes[0].set_ylim(bottom=0)
    axes[0].set_title("Brier: comparação completa")
    axes[1].set_title("Brier: detalhe com escala ampliada")
    axes[0].legend(fontsize=8)
    axes[1].ticklabel_format(axis="y", style="plain", useOffset=False)
    save(fig, "learning_curve_brier", "Validação fixa. Média dos cenários; barras: ±1 desvio padrão entre sementes, sem inferência de significância.")

    return paths


def summarize_learning_curve(comparison_path: Path, experiment: Experiment, output_dir: Path) -> dict:
    source = comparison_path.read_bytes()
    comparison = json.loads(source)
    tables = consolidate(comparison, experiment)
    if output_dir.exists():
        raise ValueError("A pasta de saída já existe; use uma nova para preservar os resultados.")
    output_dir.mkdir(parents=True)
    artifacts = []
    for name, rows in tables.items():
        path = output_dir / f"{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        artifacts.append(path)
    artifacts.extend(_plot(tables, experiment, output_dir))
    import matplotlib
    report = {"schema_version": 1, "experiment_id": experiment.config["experiment_id"],
              "created_at_utc": datetime.now(UTC).isoformat(),
              "experiment_config_sha256": experiment.config_sha256,
              "comparison_report_sha256": hashlib.sha256(source).hexdigest(),
              "summary_code_sha256": _sha256(Path(__file__)), "matplotlib_version": matplotlib.__version__,
              "source_model_evaluations": len(comparison["results"]),
              "source_baseline_evaluations": len(comparison["baseline_results"]),
              "table_rows": {name: len(rows) for name, rows in tables.items()},
              "artifacts_sha256": {path.name: _sha256(path) for path in artifacts},
              "indicated_candidate": comparison["selected_scenario"],
              "model_training_performed": False, "final_test_used": False,
              "aggregation": "Média com peso igual dos cenários dentro de cada semente; média e desvio padrão amostral entre sementes.",
              "limitations": ["As barras são descritivas e não são intervalos de confiança nem testes de significância.",
                              "A referência zona_hora usa identidade de zona; a regressão geral não usa essa variável.",
                              "Resultados de dados sintéticos e validação; não são resultados do teste final ou de condições reais."]}
    (output_dir / "learning_curve_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    experiment = load_experiment(args.experiment)
    folder = experiment.resolve_path(f"experiments/{experiment.config['output_namespace']}/learning_curve")
    report = summarize_learning_curve(args.comparison or folder / "model_comparison.json", experiment,
                                      args.output_dir or folder / "summary")
    print(f"Consolidação concluída: {report['table_rows']}; sem treinamento e sem uso do teste final.")


if __name__ == "__main__":
    main()
