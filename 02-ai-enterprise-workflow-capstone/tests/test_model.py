"""Unit tests for model training, loading, and prediction with isolated read/write."""

import tempfile
import unittest
from pathlib import Path

from ingest import ingest_data
from model import model_load, model_predict, model_train


class TestModel(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        base = Path(self.temp_dir.name)
        self.data_dir = base / "data"
        self.model_dir = base / "models"
        self.log_dir = base / "logs"
        ingest_data(data_dir=self.data_dir, seed=42)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_train_load_and_predict_specific_and_all(self) -> None:
        metrics = model_train(
            data_dir=self.data_dir,
            model_dir=self.model_dir,
            log_dir=self.log_dir,
            test_mode=True,
            countries=["all", "united_kingdom", "eire"],
        )
        self.assertIn("all", metrics)
        self.assertIn("united_kingdom", metrics)
        self.assertIn("eire", metrics)
        self.assertTrue((self.model_dir / "test-sl-all-0_1_0.joblib").exists())

        all_data, all_models = model_load(
            model_dir=self.model_dir,
            test_mode=True,
            data_dir=self.data_dir,
            log_dir=self.log_dir,
        )
        self.assertIn("all", all_models)
        self.assertIn("united_kingdom", all_data)

        pred_all = model_predict(
            country="all",
            year=2019,
            month=6,
            day=15,
            data_dir=self.data_dir,
            model_dir=self.model_dir,
            log_dir=self.log_dir,
            test_mode=True,
            all_models=all_models,
            all_data=all_data,
        )
        self.assertEqual(pred_all["country"], "all")
        self.assertGreater(pred_all["y_pred"][0], 0)

        pred_uk = model_predict(
            country="united_kingdom",
            year=2019,
            month=6,
            day=15,
            data_dir=self.data_dir,
            model_dir=self.model_dir,
            log_dir=self.log_dir,
            test_mode=True,
            all_models=all_models,
            all_data=all_data,
        )
        self.assertEqual(pred_uk["country"], "united_kingdom")
        self.assertGreater(pred_all["y_pred"][0], pred_uk["y_pred"][0])

    def test_invalid_country_raises(self) -> None:
        model_train(
            data_dir=self.data_dir,
            model_dir=self.model_dir,
            log_dir=self.log_dir,
            test_mode=True,
            countries=["all"],
        )
        with self.assertRaises(ValueError):
            model_predict(
                country="nonexistent_country",
                year=2019,
                month=6,
                day=15,
                data_dir=self.data_dir,
                model_dir=self.model_dir,
                log_dir=self.log_dir,
                test_mode=True,
            )


if __name__ == "__main__":
    unittest.main()
