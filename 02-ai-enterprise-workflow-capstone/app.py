"""Flask API for the IBM AI Enterprise Workflow Capstone."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

from flask import Flask, jsonify, request

from logger import get_performance_metrics, read_logs
from model import model_load, model_predict, model_train


def create_app(
    data_dir: str | Path | None = None,
    model_dir: str | Path | None = None,
    log_dir: str | Path | None = None,
    test_mode: bool = False,
) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__)
    app.config["DATA_DIR"] = data_dir or os.environ.get("DATA_DIR")
    app.config["MODEL_DIR"] = model_dir or os.environ.get("MODEL_DIR")
    app.config["LOG_DIR"] = log_dir or os.environ.get("LOG_DIR")
    app.config["TEST_MODE"] = test_mode

    @app.route("/", methods=["GET"])
    @app.route("/health", methods=["GET"])
    def health() -> Any:
        all_data, all_models = model_load(
            model_dir=app.config["MODEL_DIR"],
            test_mode=app.config["TEST_MODE"],
            data_dir=app.config["DATA_DIR"],
            log_dir=app.config["LOG_DIR"],
        )
        return jsonify(
            {
                "status": "ok",
                "available_countries": sorted(all_models.keys()),
                "dataset_count": len(all_data),
            }
        ), 200

    @app.route("/train", methods=["POST"])
    def train() -> Any:
        payload: Dict[str, Any] = request.get_json(silent=True) or {}
        model_type = payload.get("model_type", "random_forest")
        countries = payload.get("countries")
        results = model_train(
            data_dir=app.config["DATA_DIR"],
            model_dir=app.config["MODEL_DIR"],
            log_dir=app.config["LOG_DIR"],
            test_mode=app.config["TEST_MODE"],
            model_type=model_type,
            countries=countries,
        )
        return jsonify({"status": "trained", "metrics": results}), 200

    @app.route("/predict", methods=["POST"])
    def predict() -> Any:
        payload: Optional[Dict[str, Any]] = request.get_json(silent=True)
        if not payload:
            return jsonify({"error": "JSON request body is required."}), 400

        country = payload.get("country")
        year = payload.get("year")
        month = payload.get("month")
        day = payload.get("day")

        if country is None or year is None or month is None or day is None:
            return jsonify(
                {"error": "Fields 'country', 'year', 'month', and 'day' are required."}
            ), 400

        try:
            result = model_predict(
                country=str(country),
                year=int(year),
                month=int(month),
                day=int(day),
                data_dir=app.config["DATA_DIR"],
                model_dir=app.config["MODEL_DIR"],
                log_dir=app.config["LOG_DIR"],
                test_mode=app.config["TEST_MODE"],
            )
            return jsonify(result), 200
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/logs", methods=["GET"])
    @app.route("/logs/<log_type>", methods=["GET"])
    def logs(log_type: str = "predict") -> Any:
        if log_type not in {"train", "predict"}:
            return jsonify({"error": "log_type must be 'train' or 'predict'."}), 400

        limit = int(request.args.get("limit", 50))
        entries = read_logs(
            log_type=log_type,
            test_mode=app.config["TEST_MODE"],
            log_dir=app.config["LOG_DIR"],
            limit=limit,
        )
        performance = get_performance_metrics(
            test_mode=app.config["TEST_MODE"],
            log_dir=app.config["LOG_DIR"],
        )
        return jsonify(
            {
                "log_type": log_type,
                "performance_monitoring": performance,
                "entries": entries,
            }
        ), 200

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port, debug=False)
