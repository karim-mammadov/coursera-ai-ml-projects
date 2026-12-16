"""Unit tests for the CRISP-DM Credit Card Fraud Detection pipeline."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fraud_methodology import (
    FEATURE_COLUMNS,
    collect_credit_card_data,
    evaluate_model,
    prepare_data,
    train_models,
    understand_data,
)


def test_data_collection_and_understanding():
    df = collect_credit_card_data(n_samples=1000, fraud_rate=0.05, random_state=42)
    summary = understand_data(df)

    assert summary["row_count"] == 1001  # includes 1 injected duplicate
    assert summary["duplicate_rows"] == 1
    assert summary["negative_amounts"] == 1
    assert summary["missing_values"]["amount"] == 1
    assert summary["missing_values"]["distance_from_home_km"] == 1
    assert 0.03 <= summary["fraud_rate"] <= 0.08


def test_data_preparation_cleans_and_splits():
    df = collect_credit_card_data(n_samples=1000, fraud_rate=0.05, random_state=7)
    prepared = prepare_data(df, test_size=0.2, random_state=7)

    assert prepared.X_train.shape[1] == len(FEATURE_COLUMNS)
    assert prepared.X_test.shape[1] == len(FEATURE_COLUMNS)
    assert len(prepared.y_train) + len(prepared.y_test) == 999  # 1001 - 1 dup - 1 neg


def test_modeling_and_evaluation_achieve_strong_auc():
    df = collect_credit_card_data(n_samples=2500, fraud_rate=0.04, random_state=42)
    prepared = prepare_data(df, test_size=0.2, random_state=42)
    models = train_models(prepared, random_state=42)

    for name, model in models.items():
        metrics = evaluate_model(model, prepared.X_test, prepared.y_test)
        assert metrics["roc_auc"] > 0.90, f"{name} ROC-AUC too low: {metrics['roc_auc']}"
        assert metrics["pr_auc"] > 0.70, f"{name} PR-AUC too low: {metrics['pr_auc']}"
        cm = metrics["confusion_matrix"]
        assert cm["tp"] > 0
        assert cm["tn"] > 0
