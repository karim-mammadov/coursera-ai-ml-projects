"""Unit tests for the Flask API with isolated test directories."""

import tempfile
import unittest
from pathlib import Path

from app import create_app
from ingest import ingest_data
from model import model_train


class TestAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        base = Path(self.temp_dir.name)
        self.data_dir = base / "data"
        self.model_dir = base / "models"
        self.log_dir = base / "logs"

        ingest_data(data_dir=self.data_dir, seed=42)
        model_train(
            data_dir=self.data_dir,
            model_dir=self.model_dir,
            log_dir=self.log_dir,
            test_mode=True,
            countries=["all", "united_kingdom", "germany"],
        )
        flask_app = create_app(
            data_dir=self.data_dir,
            model_dir=self.model_dir,
            log_dir=self.log_dir,
            test_mode=True,
        )
        self.client = flask_app.test_client()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("all", data["available_countries"])

    def test_predict_all_and_specific_country(self) -> None:
        resp_all = self.client.post(
            "/predict",
            json={"country": "all", "year": 2019, "month": 6, "day": 15},
        )
        self.assertEqual(resp_all.status_code, 200)
        body_all = resp_all.get_json()
        self.assertEqual(body_all["country"], "all")
        self.assertIsInstance(body_all["y_pred"], list)

        resp_uk = self.client.post(
            "/predict",
            json={"country": "united_kingdom", "year": 2019, "month": 6, "day": 15},
        )
        self.assertEqual(resp_uk.status_code, 200)
        body_uk = resp_uk.get_json()
        self.assertEqual(body_uk["country"], "united_kingdom")
        self.assertGreater(body_all["y_pred"][0], body_uk["y_pred"][0])

    def test_predict_validation_error(self) -> None:
        resp = self.client.post("/predict", json={"country": "all"})
        self.assertEqual(resp.status_code, 400)

    def test_logs_endpoint(self) -> None:
        self.client.post(
            "/predict",
            json={"country": "germany", "year": 2019, "month": 6, "day": 15},
        )
        resp = self.client.get("/logs/predict")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["log_type"], "predict")
        self.assertGreaterEqual(data["performance_monitoring"]["total_predictions"], 1)


if __name__ == "__main__":
    unittest.main()
