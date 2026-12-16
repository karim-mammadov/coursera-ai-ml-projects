"""Model training, loading, and inference module for revenue forecasting."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ingest import load_ts
from logger import update_predict_log, update_train_log

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_VERSION = "0.1.0"

FEATURE_COLUMNS = [
    "previous_7",
    "previous_14",
    "previous_28",
    "previous_70",
    "previous_year",
    "recent_invoices",
    "recent_views",
    "day_of_week",
    "month",
]


def _resolve_model_dir(model_dir: str | Path | None = None) -> Path:
    path = Path(model_dir or os.environ.get("MODEL_DIR", DEFAULT_MODEL_DIR))
    path.mkdir(parents=True, exist_ok=True)
    return path


def _build_pipeline(model_type: str = "random_forest", seed: int = 42) -> Pipeline:
    if model_type == "ridge":
        estimator = Ridge(alpha=1.0)
    elif model_type == "gradient_boosting":
        estimator = GradientBoostingRegressor(n_estimators=120, max_depth=4, random_state=seed)
    else:
        estimator = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=seed, n_jobs=-1)

    return Pipeline([("scaler", StandardScaler()), ("model", estimator)])


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute regression evaluation metrics."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 4)}


def model_train(
    data_dir: str | Path | None = None,
    model_dir: str | Path | None = None,
    log_dir: str | Path | None = None,
    test_mode: bool = False,
    model_type: str = "random_forest",
    countries: Optional[List[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """Train and persist forecasting models for each country and 'all' combined."""
    datasets = load_ts(data_dir=data_dir)
    resolved_model_dir = _resolve_model_dir(model_dir)
    prefix = "test-" if test_mode else ""

    target_countries = countries or sorted(datasets.keys())
    results: Dict[str, Dict[str, float]] = {}

    for country in target_countries:
        if country not in datasets:
            raise ValueError(f"Country '{country}' not found in ingested datasets.")

        start_time = time.perf_counter()
        df = datasets[country].sort_values("date").reset_index(drop=True)
        X = df[FEATURE_COLUMNS].to_numpy()
        y = df["target_revenue_30d"].to_numpy()

        # Time-ordered 80/20 split for evaluation
        split_idx = max(1, int(len(df) * 0.8))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        eval_pipe = _build_pipeline(model_type=model_type)
        eval_pipe.fit(X_train, y_train)
        y_pred = eval_pipe.predict(X_test) if len(X_test) > 0 else eval_pipe.predict(X_train)
        y_ref = y_test if len(X_test) > 0 else y_train
        metrics = evaluate_predictions(y_ref, y_pred)

        # Fit final model on full dataset
        final_pipe = _build_pipeline(model_type=model_type)
        final_pipe.fit(X, y)

        artifact = {
            "pipeline": final_pipe,
            "country": country,
            "model_type": model_type,
            "model_version": MODEL_VERSION,
            "feature_columns": FEATURE_COLUMNS,
            "metrics": metrics,
        }
        model_path = resolved_model_dir / f"{prefix}sl-{country}-{MODEL_VERSION.replace('.', '_')}.joblib"
        joblib.dump(artifact, model_path)

        runtime_sec = time.perf_counter() - start_time
        update_train_log(
            country=country,
            model_name=model_type,
            model_version=MODEL_VERSION,
            metrics=metrics,
            runtime_sec=runtime_sec,
            test_mode=test_mode,
            log_dir=log_dir,
        )
        results[country] = metrics

    return results


def model_load(
    model_dir: str | Path | None = None,
    test_mode: bool = False,
    data_dir: str | Path | None = None,
    log_dir: str | Path | None = None,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Dict[str, Any]]]:
    """Load persisted models and processed time-series datasets."""
    resolved_model_dir = _resolve_model_dir(model_dir)
    prefix = "test-" if test_mode else ""
    pattern = f"{prefix}sl-*.joblib"

    model_files = sorted(resolved_model_dir.glob(pattern))
    if not model_files:
        model_train(
            data_dir=data_dir,
            model_dir=resolved_model_dir,
            log_dir=log_dir,
            test_mode=test_mode,
        )
        model_files = sorted(resolved_model_dir.glob(pattern))

    models: Dict[str, Dict[str, Any]] = {}
    for path in model_files:
        artifact = joblib.load(path)
        models[artifact["country"]] = artifact

    datasets = load_ts(data_dir=data_dir)
    return datasets, models


def model_predict(
    country: str,
    year: int,
    month: int,
    day: int,
    data_dir: str | Path | None = None,
    model_dir: str | Path | None = None,
    log_dir: str | Path | None = None,
    test_mode: bool = False,
    all_models: Optional[Dict[str, Dict[str, Any]]] = None,
    all_data: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict[str, Any]:
    """Predict 30-day revenue for a specific country or 'all' countries combined."""
    start_time = time.perf_counter()
    target_country = country.strip().lower().replace(" ", "_")

    if all_models is None or all_data is None:
        all_data, all_models = model_load(
            model_dir=model_dir,
            test_mode=test_mode,
            data_dir=data_dir,
            log_dir=log_dir,
        )

    if target_country not in all_models:
        available = sorted(all_models.keys())
        raise ValueError(f"Unsupported country '{country}'. Available: {available}")

    df = all_data[target_country]
    target_dt = pd.Timestamp(year=int(year), month=int(month), day=int(day))

    # Find nearest historical observation on or before target date
    subset = df[df["date"] <= target_dt]
    row = subset.iloc[-1] if not subset.empty else df.iloc[-1]

    features = row[FEATURE_COLUMNS].to_numpy(dtype=float).reshape(1, -1)
    # Update calendar features to requested target date
    features[0, FEATURE_COLUMNS.index("day_of_week")] = float(target_dt.dayofweek)
    features[0, FEATURE_COLUMNS.index("month")] = float(target_dt.month)

    artifact = all_models[target_country]
    y_pred = float(artifact["pipeline"].predict(features)[0])
    runtime_sec = time.perf_counter() - start_time

    update_predict_log(
        country=target_country,
        target_date=target_dt.strftime("%Y-%m-%d"),
        y_pred=y_pred,
        model_version=artifact["model_version"],
        runtime_sec=runtime_sec,
        test_mode=test_mode,
        log_dir=log_dir,
    )

    return {
        "country": target_country,
        "target_date": target_dt.strftime("%Y-%m-%d"),
        "y_pred": [round(y_pred, 2)],
        "model_version": artifact["model_version"],
        "model_type": artifact["model_type"],
    }
