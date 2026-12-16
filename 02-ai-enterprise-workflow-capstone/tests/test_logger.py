"""Unit tests for logging and performance monitoring with isolated read/write."""

import tempfile
import unittest
from pathlib import Path

from logger import (
    get_performance_metrics,
    read_logs,
    update_predict_log,
    update_train_log,
)


class TestLogger(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.log_dir = Path(self.temp_dir.name) / "logs"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_train_log_write_and_read(self) -> None:
        entry = update_train_log(
            country="all",
            model_name="random_forest",
            model_version="0.1.0",
            metrics={"rmse": 123.45, "mae": 98.76, "r2": 0.91},
            runtime_sec=0.42,
            test_mode=True,
            log_dir=self.log_dir,
        )
        self.assertEqual(entry["country"], "all")
        self.assertTrue((self.log_dir / "test-train.log.csv").exists())

        rows = read_logs("train", test_mode=True, log_dir=self.log_dir)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["model_name"], "random_forest")

    def test_predict_log_and_performance_monitoring(self) -> None:
        update_train_log(
            country="united_kingdom",
            model_name="random_forest",
            model_version="0.1.0",
            metrics={"rmse": 250.0, "mae": 180.0, "r2": 0.88},
            runtime_sec=0.35,
            test_mode=True,
            log_dir=self.log_dir,
        )
        update_predict_log(
            country="united_kingdom",
            target_date="2019-06-15",
            y_pred=380000.5,
            model_version="0.1.0",
            runtime_sec=0.012,
            test_mode=True,
            log_dir=self.log_dir,
        )
        update_predict_log(
            country="all",
            target_date="2019-06-15",
            y_pred=750000.0,
            model_version="0.1.0",
            runtime_sec=0.018,
            test_mode=True,
            log_dir=self.log_dir,
        )

        perf = get_performance_metrics(test_mode=True, log_dir=self.log_dir)
        self.assertEqual(perf["total_predictions"], 2)
        self.assertEqual(perf["total_train_runs"], 1)
        self.assertEqual(perf["latest_train_rmse"], 250.0)
        self.assertIn("all", perf["countries_predicted"])
        self.assertIn("united_kingdom", perf["countries_predicted"])
        self.assertGreater(perf["avg_prediction_latency_sec"], 0.0)


if __name__ == "__main__":
    unittest.main()
