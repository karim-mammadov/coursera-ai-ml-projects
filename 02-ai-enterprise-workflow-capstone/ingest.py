"""Automated data ingestion module for the AI Enterprise Workflow Capstone.

Generates and ingests multi-country daily revenue time-series data into
standardized raw and processed datasets for model training and EDA.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"

COUNTRIES = [
    "united_kingdom",
    "eire",
    "germany",
    "france",
    "spain",
    "netherlands",
    "portugal",
    "switzerland",
    "singapore",
    "australia",
]

COUNTRY_BASE_REVENUE: Dict[str, float] = {
    "united_kingdom": 12500.0,
    "eire": 2400.0,
    "germany": 2100.0,
    "france": 1950.0,
    "spain": 1200.0,
    "netherlands": 1650.0,
    "portugal": 850.0,
    "switzerland": 1100.0,
    "singapore": 950.0,
    "australia": 1300.0,
}


def generate_synthetic_transactions(
    start_date: str = "2017-11-01",
    end_date: str = "2019-07-31",
    seed: int = 42,
) -> pd.DataFrame:
    """Create a realistic multi-country daily transaction dataset."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    records = []

    day_index = np.arange(len(dates))
    yearly_seasonality = 1.0 + 0.25 * np.sin(2 * np.pi * (day_index - 30) / 365.25)
    weekly_seasonality = np.where(dates.dayofweek < 5, 1.08, 0.78)
    growth_trend = 1.0 + 0.0004 * day_index

    for country in COUNTRIES:
        base = COUNTRY_BASE_REVENUE[country]
        country_phase = rng.uniform(0, 2 * np.pi)
        noise = rng.normal(loc=1.0, scale=0.12, size=len(dates))
        local_wave = 1.0 + 0.08 * np.sin(2 * np.pi * day_index / 90.0 + country_phase)

        revenue = np.maximum(
            50.0,
            base * yearly_seasonality * weekly_seasonality * growth_trend * local_wave * noise,
        )
        purchases = np.maximum(1, np.round(revenue / rng.uniform(35.0, 55.0, size=len(dates))).astype(int))
        unique_invoices = np.maximum(1, np.round(purchases * rng.uniform(0.35, 0.65, size=len(dates))).astype(int))
        unique_streams = np.maximum(1, np.round(purchases * rng.uniform(0.45, 0.80, size=len(dates))).astype(int))
        total_views = np.maximum(unique_invoices, np.round(unique_invoices * rng.uniform(4.0, 9.0, size=len(dates))).astype(int))

        for i, dt in enumerate(dates):
            records.append(
                {
                    "date": dt.strftime("%Y-%m-%d"),
                    "year": int(dt.year),
                    "month": int(dt.month),
                    "day": int(dt.day),
                    "country": country,
                    "purchases": int(purchases[i]),
                    "unique_invoices": int(unique_invoices[i]),
                    "unique_streams": int(unique_streams[i]),
                    "total_views": int(total_views[i]),
                    "revenue": round(float(revenue[i]), 2),
                }
            )

    return pd.DataFrame(records)


def engineer_time_series_features(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily data and compute rolling/lag features for forecasting."""
    ts = df.copy()
    ts["date"] = pd.to_datetime(ts["date"])
    ts = ts.sort_values("date").reset_index(drop=True)

    # Target: next 30-day rolling revenue sum (or 30-day forward revenue proxy)
    ts["previous_7"] = ts["revenue"].rolling(window=7, min_periods=1).sum()
    ts["previous_14"] = ts["revenue"].rolling(window=14, min_periods=1).sum()
    ts["previous_28"] = ts["revenue"].rolling(window=28, min_periods=1).sum()
    ts["previous_70"] = ts["revenue"].rolling(window=70, min_periods=1).sum()
    ts["previous_year"] = ts["revenue"].shift(365).fillna(ts["revenue"].mean())
    ts["recent_invoices"] = ts["unique_invoices"].rolling(window=28, min_periods=1).sum()
    ts["recent_views"] = ts["total_views"].rolling(window=28, min_periods=1).sum()
    ts["day_of_week"] = ts["date"].dt.dayofweek
    ts["month"] = ts["date"].dt.month
    ts["year"] = ts["date"].dt.year
    ts["day"] = ts["date"].dt.day

    # 30-day target revenue (smoothed 30-day revenue window)
    ts["target_revenue_30d"] = (
        ts["revenue"].rolling(window=30, min_periods=1).sum().shift(-29).fillna(ts["revenue"] * 30.0)
    )
    return ts


def ingest_data(data_dir: str | Path | None = None, seed: int = 42) -> Tuple[Path, Path]:
    """Run automated data ingestion and persist raw + processed time-series files."""
    base_dir = Path(data_dir or os.environ.get("DATA_DIR", DEFAULT_DATA_DIR))
    raw_dir = base_dir / "raw"
    processed_dir = base_dir / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    raw_df = generate_synthetic_transactions(seed=seed)
    raw_path = raw_dir / "transactions_raw.csv"
    raw_df.to_csv(raw_path, index=False)

    # Per-country time-series files
    for country, group in raw_df.groupby("country"):
        ts_country = engineer_time_series_features(group)
        ts_country.to_csv(processed_dir / f"ts-{country}.csv", index=False)

    # Combined 'all' countries time-series file
    all_agg = (
        raw_df.groupby(["date", "year", "month", "day"], as_index=False)
        .agg(
            {
                "purchases": "sum",
                "unique_invoices": "sum",
                "unique_streams": "sum",
                "total_views": "sum",
                "revenue": "sum",
            }
        )
    )
    all_agg["country"] = "all"
    ts_all = engineer_time_series_features(all_agg)
    ts_all.to_csv(processed_dir / "ts-all.csv", index=False)

    return raw_path, processed_dir


def load_ts(data_dir: str | Path | None = None) -> Dict[str, pd.DataFrame]:
    """Load all processed time-series CSVs keyed by country name (including 'all')."""
    base_dir = Path(data_dir or os.environ.get("DATA_DIR", DEFAULT_DATA_DIR))
    processed_dir = base_dir / "processed"
    if not processed_dir.exists() or not any(processed_dir.glob("ts-*.csv")):
        ingest_data(base_dir)

    datasets: Dict[str, pd.DataFrame] = {}
    for csv_path in sorted(processed_dir.glob("ts-*.csv")):
        key = csv_path.stem.replace("ts-", "")
        df = pd.read_csv(csv_path)
        df["date"] = pd.to_datetime(df["date"])
        datasets[key] = df
    return datasets


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated data ingestion script.")
    parser.add_argument("--data-dir", type=str, default=None, help="Target data directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    raw_path, processed_dir = ingest_data(data_dir=args.data_dir, seed=args.seed)
    print(f"Ingestion complete. Raw data: {raw_path}")
    print(f"Processed time-series directory: {processed_dir}")


if __name__ == "__main__":
    main()
