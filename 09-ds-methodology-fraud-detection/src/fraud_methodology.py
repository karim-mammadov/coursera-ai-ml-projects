"""CRISP-DM Credit Card Fraud Detection Pipeline.

Implements each stage of the CRISP-DM methodology:
1. Data Collection (synthetic realistic transaction generator)
2. Data Understanding (summary statistics & quality checks)
3. Data Preparation (cleaning, scaling, train/test split)
4. Modeling (Logistic Regression & Random Forest classifiers)
5. Evaluation (ROC-AUC, PR-AUC, Precision, Recall, F1, Confusion Matrix)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "amount",
    "hour_of_day",
    "distance_from_home_km",
    "is_foreign_transaction",
    "is_high_risk_merchant",
    "tx_count_last_24h",
]
TARGET_COLUMN = "is_fraud"


@dataclass
class PreparedData:
    """Container for train/test splits and fitted scaler."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler
    feature_names: list[str]


def collect_credit_card_data(
    n_samples: int = 5000,
    fraud_rate: float = 0.03,
    random_state: int = 42,
    inject_dirty_rows: bool = True,
) -> pd.DataFrame:
    """Simulate data collection from a payment processor transaction log.

    Args:
        n_samples: Total number of transactions to generate.
        fraud_rate: Approximate proportion of fraudulent transactions.
        random_state: Seed for reproducibility.
        inject_dirty_rows: Whether to include realistic missing/duplicate/outlier
            records for demonstrating Data Preparation.

    Returns:
        Raw transaction DataFrame.
    """
    rng = np.random.default_rng(random_state)
    n_fraud = max(1, int(round(n_samples * fraud_rate)))
    n_legit = n_samples - n_fraud

    legit = pd.DataFrame(
        {
            "transaction_id": [f"TX-{i:06d}" for i in range(n_legit)],
            "amount": rng.lognormal(mean=3.5, sigma=0.8, size=n_legit).round(2),
            "hour_of_day": rng.integers(6, 23, size=n_legit),
            "distance_from_home_km": rng.exponential(scale=12.0, size=n_legit).round(2),
            "is_foreign_transaction": rng.binomial(1, 0.04, size=n_legit),
            "is_high_risk_merchant": rng.binomial(1, 0.05, size=n_legit),
            "tx_count_last_24h": rng.poisson(lam=2.0, size=n_legit),
            TARGET_COLUMN: 0,
        }
    )

    fraud = pd.DataFrame(
        {
            "transaction_id": [f"TX-{i:06d}" for i in range(n_legit, n_samples)],
            "amount": rng.lognormal(mean=5.4, sigma=0.9, size=n_fraud).round(2),
            "hour_of_day": rng.integers(0, 24, size=n_fraud),
            "distance_from_home_km": rng.exponential(scale=85.0, size=n_fraud).round(2),
            "is_foreign_transaction": rng.binomial(1, 0.55, size=n_fraud),
            "is_high_risk_merchant": rng.binomial(1, 0.45, size=n_fraud),
            "tx_count_last_24h": rng.poisson(lam=6.5, size=n_fraud),
            TARGET_COLUMN: 1,
        }
    )

    df = pd.concat([legit, fraud], ignore_index=True)
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    if inject_dirty_rows and len(df) >= 20:
        # Inject missing values in non-target numeric columns
        df.loc[0, "amount"] = np.nan
        df.loc[1, "distance_from_home_km"] = np.nan
        # Inject an invalid negative amount
        df.loc[2, "amount"] = -25.00
        # Inject a duplicate transaction row
        df = pd.concat([df, df.iloc[[3]]], ignore_index=True)

    return df


def understand_data(df: pd.DataFrame) -> dict[str, Any]:
    """Compute Data Understanding diagnostics on the raw DataFrame."""
    return {
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "missing_values": {col: int(cnt) for col, cnt in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "negative_amounts": int((df["amount"] < 0).sum()) if "amount" in df else 0,
        "fraud_count": int(df[TARGET_COLUMN].sum()),
        "fraud_rate": float(df[TARGET_COLUMN].mean()),
    }


def prepare_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> PreparedData:
    """Clean, deduplicate, impute, split, and scale transaction features."""
    cleaned = df.drop_duplicates().copy()

    # Remove invalid negative transaction amounts
    cleaned = cleaned[cleaned["amount"].isna() | (cleaned["amount"] >= 0)].copy()

    # Impute missing numeric values using training-safe medians
    for col in ["amount", "distance_from_home_km"]:
        if cleaned[col].isna().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    X = cleaned[FEATURE_COLUMNS].values
    y = cleaned[TARGET_COLUMN].values.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return PreparedData(
        X_train=X_train_scaled,
        X_test=X_test_scaled,
        y_train=y_train,
        y_test=y_test,
        scaler=scaler,
        feature_names=list(FEATURE_COLUMNS),
    )


def train_models(
    prepared: PreparedData,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train Logistic Regression and Random Forest fraud classifiers."""
    log_reg = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=random_state,
    )
    log_reg.fit(prepared.X_train, prepared.y_train)

    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=8,
        class_weight="balanced",
        random_state=random_state,
    )
    rf.fit(prepared.X_train, prepared.y_train)

    return {
        "logistic_regression": log_reg,
        "random_forest": rf,
    }


def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate a fitted binary classifier on held-out test data."""
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "pr_auc": float(average_precision_score(y_test, y_prob)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
