"""EDA, baseline vs multiple-model comparison, and visualization script."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ingest import ingest_data, load_ts
from model import FEATURE_COLUMNS, evaluate_predictions, model_train

FIGURES_DIR = Path(__file__).resolve().parent / "figures"


def run_eda_visualizations(data_dir: Path | None = None, figures_dir: Path = FIGURES_DIR) -> List[Path]:
    """Generate EDA plots from the ingested raw and processed data."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    raw_path, _ = ingest_data(data_dir=data_dir)
    raw_df = pd.read_csv(raw_path)
    raw_df["date"] = pd.to_datetime(raw_df["date"])

    # 1. Total Revenue by Country
    country_rev = (
        raw_df.groupby("country")["revenue"]
        .sum()
        .sort_values(ascending=True)
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    country_rev.plot(kind="barh", ax=ax, color="#2563eb")
    ax.set_title("EDA: Total Revenue by Country")
    ax.set_xlabel("Total Revenue")
    ax.set_ylabel("Country")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plot1 = figures_dir / "eda_revenue_by_country.png"
    fig.savefig(plot1, dpi=150)
    plt.close(fig)

    # 2. Monthly Revenue Trend (All Countries Combined)
    raw_df["year_month"] = raw_df["date"].dt.to_period("M").astype(str)
    monthly = raw_df.groupby("year_month")["revenue"].sum()

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(monthly.index, monthly.values, marker="o", linewidth=2, color="#0f766e")
    ax.set_title("EDA: Monthly Revenue Trend (All Countries)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plot2 = figures_dir / "eda_monthly_trend.png"
    fig.savefig(plot2, dpi=150)
    plt.close(fig)

    return [plot1, plot2]


def compare_models_vs_baseline(
    data_dir: Path | None = None,
    figures_dir: Path = FIGURES_DIR,
) -> Dict[str, Dict[str, float]]:
    """Compare a baseline model against Ridge, RandomForest, and GradientBoosting."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    datasets = load_ts(data_dir=data_dir)
    df = datasets["all"].sort_values("date").reset_index(drop=True)

    X = df[FEATURE_COLUMNS].to_numpy()
    y = df["target_revenue_30d"].to_numpy()

    split_idx = int(len(df) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    candidates = {
        "Baseline (Mean)": Pipeline([("scaler", StandardScaler()), ("model", DummyRegressor(strategy="mean"))]),
        "Ridge Regression": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
        "Random Forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", GradientBoostingRegressor(n_estimators=120, max_depth=4, random_state=42)),
            ]
        ),
    }

    comparison: Dict[str, Dict[str, float]] = {}
    predictions: Dict[str, np.ndarray] = {}

    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        comparison[name] = evaluate_predictions(y_test, y_pred)
        predictions[name] = y_pred

    # Save metrics JSON
    metrics_path = figures_dir / "model_comparison.json"
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(comparison, fh, indent=2)

    # Plot Model vs Baseline Comparison (RMSE bar chart + test-set forecast)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    names = list(comparison.keys())
    rmses = [comparison[n]["rmse"] for n in names]
    colors = ["#94a3b8", "#3b82f6", "#10b981", "#f59e0b"]
    axes[0].bar(names, rmses, color=colors)
    axes[0].set_title("Model Comparison vs Baseline (RMSE - Lower is Better)")
    axes[0].set_ylabel("RMSE")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    test_dates = df["date"].iloc[split_idx:]
    axes[1].plot(test_dates, y_test, label="Actual", color="#111827", linewidth=2)
    axes[1].plot(test_dates, predictions["Baseline (Mean)"], label="Baseline (Mean)", linestyle="--", color="#94a3b8")
    axes[1].plot(test_dates, predictions["Random Forest"], label="Random Forest", color="#10b981", alpha=0.85)
    axes[1].plot(test_dates, predictions["Gradient Boosting"], label="Gradient Boosting", color="#f59e0b", alpha=0.85)
    axes[1].set_title("Test-Set Forecast: Baseline vs ML Models")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("30-Day Revenue")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    comp_plot = figures_dir / "model_vs_baseline_comparison.png"
    fig.savefig(comp_plot, dpi=150)
    plt.close(fig)

    return comparison


def main() -> None:
    eda_plots = run_eda_visualizations()
    print(f"Generated EDA plots: {[str(p) for p in eda_plots]}")

    comparison = compare_models_vs_baseline()
    print("Model vs Baseline Comparison:")
    for model_name, metrics in comparison.items():
        print(f"  {model_name}: {metrics}")

    train_results = model_train()
    print(f"Trained production models for {len(train_results)} targets: {sorted(train_results.keys())}")


if __name__ == "__main__":
    main()
