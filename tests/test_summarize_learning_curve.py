"""Verifica agregações e rejeita comparações incompletas antes de gerar gráficos."""

import hashlib
import importlib.util
import json
import unittest
from copy import deepcopy
from statistics import fmean, stdev
from unittest.mock import patch

from experiment_fixtures import small_experiment
from smartlighting_ml.compare_models import compare_experiment
from smartlighting_ml.summarize_learning_curve import consolidate, summarize_learning_curve


class LearningCurveSummaryTests(unittest.TestCase):
    def setUp(self):
        fixture = small_experiment()
        self.root, self.experiment, processed = fixture.__enter__()
        self.addCleanup(fixture.__exit__, None, None, None)
        self.comparison = compare_experiment(processed, self.experiment, include_learning_curve=True)

    def test_aggregation_uses_seed_means_and_sample_deviation(self):
        tables = consolidate(self.comparison, self.experiment)
        self.assertEqual({name: len(rows) for name, rows in tables.items()}, {"metrics_summary": 10})
        row = next(row for row in tables["metrics_summary"]
                   if row["method"] == "development" and row["training_days"] == 1)
        means = [fmean(item["metrics"]["brier"] for item in self.comparison["results"]
                       if item["seed"] == seed and item["trained_on"] == "development"
                       and item["training_days"] == 1) for seed in (42, 43, 44)]
        self.assertAlmostEqual(row["brier_mean"], fmean(means))
        self.assertAlmostEqual(row["brier_sample_std"], stdev(means))

    def test_rejects_missing_or_duplicate_comparison(self):
        for collection in ("results", "baseline_results"):
            for duplicate in (False, True):
                report = deepcopy(self.comparison)
                if duplicate:
                    report[collection].append(report[collection][0])
                else:
                    report[collection].pop(0)
                with self.assertRaises(ValueError):
                    consolidate(report, self.experiment)

    def test_rejects_invalid_short_history_metrics_or_pwm(self):
        for field in ("metrics", "mean_zone_pwm", "levels"):
            report = deepcopy(self.comparison)
            row = next(row for row in report["results"] if row["training_days"] == 1)
            if field == "metrics":
                row[field]["brier"] = float("nan")
            elif field == "mean_zone_pwm":
                row[field] += 1
            else:
                row[field]["low"]["windows"] += 1
            with self.assertRaises(ValueError):
                consolidate(report, self.experiment)

    def test_rejects_changed_observed_activity_between_models(self):
        report = deepcopy(self.comparison)
        row = next(row for row in report["results"] if row["training_days"] == 1)
        level = next(level for level in row["levels"].values() if level["active_windows"] > 0)
        level["active_windows"] -= 1
        with self.assertRaisesRegex(ValueError, "atividade observada"):
            consolidate(report, self.experiment)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "dependência opcional reports não instalada")
    def test_writes_tables_and_figures_without_retraining_or_overwriting(self):
        path = self.root / "comparison.json"
        path.write_text(json.dumps(self.comparison), encoding="utf-8")
        output = self.root / "summary"
        with patch("smartlighting_ml.compare_models.fit_poisson", side_effect=AssertionError("retreinou")):
            report = summarize_learning_curve(path, self.experiment, output)
        self.assertEqual(set(report["artifacts_sha256"]), {
            "metrics_summary.csv", "learning_curve_brier.png", "learning_curve_brier.svg",
        })
        self.assertEqual({item.name for item in output.iterdir()}, {
            "metrics_summary.csv", "learning_curve_brier.png", "learning_curve_brier.svg",
            "learning_curve_summary.json",
        })
        self.assertFalse(report["final_test_used"])
        for name, expected in report["artifacts_sha256"].items():
            self.assertEqual(hashlib.sha256((output / name).read_bytes()).hexdigest(), expected)
        with self.assertRaisesRegex(ValueError, "já existe"):
            summarize_learning_curve(path, self.experiment, output)
