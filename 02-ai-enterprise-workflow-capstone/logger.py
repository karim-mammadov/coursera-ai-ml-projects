"""Logging and performance monitoring module for the AI Enterprise Workflow Capstone."""

from __future__ import annotations

import csv
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

DEFAULT_LOG_DIR = Path(__file__).resolve().parent / "logs"

TRAIN_LOG_COLUMNS = [
    "event_id",
    "timestamp",
    "country",
    "model_name",
    "model_version",
    "rmse",
    "mae",
    "r2",
    "runtime_sec",
    "test_mode",
]

PREDICT_LOG_COLUMNS = [
    "event_id",
    "timestamp",
    "country",
    "target_date",
    "y_pred",
    "model_version",
    "runtime_sec",
    "test_mode",
]


def _resolve_log_dir(log_dir: str | Path | None = None) -> Path:
    path = Path(log_dir or os.environ.get("LOG_DIR", DEFAULT_LOG_DIR))
    path.mkdir(parents=True, exist_ok=True)
    return path


def _append_csv_row(file_path: Path, columns: List[str], row: Dict[str, Any]) -> None:
    file_exists = file_path.exists()
    with open(file_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        if not file_exists:
            writer.writeheader()
        writer.writerow({col: row.get(col, "") for col in columns})


def update_train_log(
    country: str,
    model_name: str,
    model_version: str,
    metrics: Dict[str, float],
    runtime_sec: float,
    test_mode: bool = False,
    log_dir: str | Path | None = None,
) -> Dict[str, Any]:
    """Record a model training run to the training log."""
    resolved = _resolve_log_dir(log_dir)
    prefix = "test-" if test_mode else ""
    log_path = resolved / f"{prefix}train.log.csv"

    entry = {
        "event_id": str(uuid.uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "country": country,
        "model_name": model_name,
        "model_version": model_version,
        "rmse": round(float(metrics.get("rmse", 0.0)), 4),
        "mae": round(float(metrics.get("mae", 0.0)), 4),
        "r2": round(float(metrics.get("r2", 0.0)), 4),
        "runtime_sec": round(float(runtime_sec), 4),
        "test_mode": bool(test_mode),
    }
    _append_csv_row(log_path, TRAIN_LOG_COLUMNS, entry)
    return entry


def update_predict_log(
    country: str,
    target_date: str,
    y_pred: float,
    model_version: str,
    runtime_sec: float,
    test_mode: bool = False,
    log_dir: str | Path | None = None,
) -> Dict[str, Any]:
    """Record a model prediction request to the prediction log."""
    resolved = _resolve_log_dir(log_dir)
    prefix = "test-" if test_mode else ""
    log_path = resolved / f"{prefix}predict.log.csv"

    entry = {
        "event_id": str(uuid.uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "country": country,
        "target_date": target_date,
        "y_pred": round(float(y_pred), 2),
        "model_version": model_version,
        "runtime_sec": round(float(runtime_sec), 6),
        "test_mode": bool(test_mode),
    }
    _append_csv_row(log_path, PREDICT_LOG_COLUMNS, entry)
    return entry


def read_logs(
    log_type: str = "predict",
    test_mode: bool = False,
    log_dir: str | Path | None = None,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    """Read recent log entries for 'train' or 'predict'."""
    if log_type not in {"train", "predict"}:
        raise ValueError(f"Unsupported log_type: {log_type}. Expected 'train' or 'predict'.")

    resolved = _resolve_log_dir(log_dir)
    prefix = "test-" if test_mode else ""
    log_path = resolved / f"{prefix}{log_type}.log.csv"
    if not log_path.exists():
        return []

    with open(log_path, "r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return rows[-limit:]


def get_performance_metrics(
    test_mode: bool = False,
    log_dir: str | Path | None = None,
) -> Dict[str, Any]:
    """Compute performance monitoring summary from train and predict logs."""
    train_logs = read_logs("train", test_mode=test_mode, log_dir=log_dir, limit=500)
    predict_logs = read_logs("predict", test_mode=test_mode, log_dir=log_dir, limit=1000)

    pred_latencies = [float(r["runtime_sec"]) for r in predict_logs if r.get("runtime_sec")]
    pred_values = [float(r["y_pred"]) for r in predict_logs if r.get("y_pred")]
    train_rmses = [float(r["rmse"]) for r in train_logs if r.get("rmse")]

    return {
        "total_predictions": len(predict_logs),
        "total_train_runs": len(train_logs),
        "avg_prediction_latency_sec": round(sum(pred_latencies) / len(pred_latencies), 6)
        if pred_latencies
        else 0.0,
        "max_prediction_latency_sec": round(max(pred_latencies), 6) if pred_latencies else 0.0,
        "mean_predicted_revenue": round(sum(pred_values) / len(pred_values), 2) if pred_values else 0.0,
        "latest_train_rmse": train_rmses[-1] if train_rmses else None,
        "countries_predicted": sorted({r["country"] for r in predict_logs if r.get("country")}),
    }
