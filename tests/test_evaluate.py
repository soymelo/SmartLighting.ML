import math
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

from smartlighting_ml.experiment import load_experiment
from smartlighting_ml.generate import scenario_fingerprint

from smartlighting_ml.evaluate import (
    calculate_metrics,
    hour_zone_predictions,
    split_chronologically,
    split_experiment,
    select_training_window,
)


class EvaluateTests(unittest.TestCase):
    def test_local_date_defines_train_test_boundary(self) -> None:
        metadata = {"start_local": "2026-08-01", "days": 2, "utc_offset_hours": -3}
        examples = [
            {"prediction_at_utc": datetime(2026, 8, 2, 2, 45, tzinfo=UTC)},
            {"prediction_at_utc": datetime(2026, 8, 2, 3, tzinfo=UTC)},
        ]
        train, test, cutoff = split_chronologically(examples, metadata, 1)
        self.assertEqual(train, examples[:1])
        self.assertEqual(test, examples[1:])
        self.assertEqual(cutoff, examples[1]["prediction_at_utc"])

    def test_hour_zone_mean_uses_only_training_targets(self) -> None:
        train = [
            {"zone_id": "Z01", "local_hour": 19, "next_15m_count": 0},
            {"zone_id": "Z01", "local_hour": 19, "next_15m_count": 2},
        ]
        test = [{"zone_id": "Z01", "local_hour": 19, "next_15m_count": 20}]
        self.assertEqual(hour_zone_predictions(train, test), [(1.0, 0.5)])

    def test_metrics_separate_count_error_from_activity_alerts(self) -> None:
        test = [{"next_15m_count": 0}, {"next_15m_count": 2}]
        metrics = calculate_metrics(test, [(0.0, 0.0), (1.0, 0.8)])
        self.assertEqual(metrics["mae"], 0.5)
        self.assertAlmostEqual(metrics["rmse"], math.sqrt(0.5))
        self.assertAlmostEqual(metrics["brier"], 0.02)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["alert_rate"], 0.5)


class ExperimentSplitTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(__file__).resolve().parents[1]
        self.experiment = load_experiment(root / "config/experiment_730_days.json")
        self.metadata = {
            "source": "synthetic", "scenario_id": "development", "seed": 42,
            "start_local": "2025-01-01", "days": 730, "utc_offset_hours": -3,
            "window_minutes": 15,
            "scenario_sha256": scenario_fingerprint(self.experiment.scenarios["development"]),
        }
        self.start = datetime(2025, 1, 1, 3, tzinfo=UTC)
        self.validation_start = self.start + timedelta(days=550)
        self.test_start = self.start + timedelta(days=640)
        self.end = self.start + timedelta(days=730)
        self.examples = [
            {"prediction_at_utc": self.start + timedelta(hours=1)},
            {"prediction_at_utc": self.validation_start - timedelta(minutes=15)},
            {"prediction_at_utc": self.validation_start},
            {"prediction_at_utc": self.test_start - timedelta(minutes=15)},
            {"prediction_at_utc": self.test_start},
            {"prediction_at_utc": self.end - timedelta(minutes=15)},
        ]

    def test_local_boundaries_belong_to_the_next_partition(self) -> None:
        original = [dict(row) for row in self.examples]
        training, validation, test = split_experiment(self.examples, self.metadata, self.experiment)
        self.assertEqual(training, self.examples[:2])
        self.assertEqual(validation, self.examples[2:4])
        self.assertEqual(test, self.examples[4:])
        self.assertEqual(len(training + validation + test), len(self.examples))
        self.assertEqual(self.examples, original)
        self.assertEqual(self.validation_start.isoformat(), "2026-07-05T03:00:00+00:00")
        self.assertEqual(self.test_start.isoformat(), "2026-10-03T03:00:00+00:00")

    def test_rejects_out_of_period_or_naive_timestamps(self) -> None:
        for invalid in (self.start - timedelta(minutes=15), self.end,
                        self.validation_start.replace(tzinfo=None), "2025-01-01"):
            with self.subTest(timestamp=invalid):
                with self.assertRaisesRegex(ValueError, "fora do período"):
                    split_experiment(self.examples + [{"prediction_at_utc": invalid}], self.metadata, self.experiment)

    def test_rejects_empty_partitions_and_wrong_dataset(self) -> None:
        for examples in ([], self.examples[:2], self.examples[2:]):
            with self.assertRaisesRegex(ValueError, "vazio"):
                split_experiment(examples, self.metadata, self.experiment)
        with self.assertRaisesRegex(ValueError, "Semente"):
            split_experiment(self.examples, self.metadata | {"seed": 99}, self.experiment)

    def test_learning_windows_share_the_same_validation_boundary(self) -> None:
        training = [
            {"prediction_at_utc": self.start + timedelta(hours=1)},
            *({"prediction_at_utc": self.validation_start - timedelta(days=days)}
              for days in (365, 90, 21)),
            {"prediction_at_utc": self.validation_start - timedelta(minutes=15)},
        ]
        for days, expected in ((21, training[3:]), (90, training[2:]),
                               (365, training[1:]), (550, training)):
            with self.subTest(days=days):
                selected = select_training_window(training, self.metadata, self.experiment, days)
                self.assertEqual(selected, expected)
                self.assertLess(max(row["prediction_at_utc"] for row in selected), self.validation_start)

    def test_learning_window_rejects_validation_rows_or_unknown_duration(self) -> None:
        training = self.examples[:2]
        with self.assertRaisesRegex(ValueError, "fora do período"):
            select_training_window(training + [self.examples[2]], self.metadata, self.experiment, 21)
        for duration in (0, 22, 551, True):
            with self.assertRaisesRegex(ValueError, "Duração"):
                select_training_window(training, self.metadata, self.experiment, duration)
        with self.assertRaisesRegex(ValueError, "vazio"):
            select_training_window(training[:1], self.metadata, self.experiment, 21)
