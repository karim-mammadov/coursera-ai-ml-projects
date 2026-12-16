"""Shared evaluation and visualization helpers for agricultural land classification models."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def print_metrics(y_true, y_pred, y_prob=None, label: str = "Model") -> dict[str, float]:
    """Compute and print classification metrics, confusion matrix, and classification report."""
    y_true_arr = np.asarray(y_true).astype(int).flatten()
    y_pred_arr = np.asarray(y_pred).astype(int).flatten()

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec = float(precision_score(y_true_arr, y_pred_arr, zero_division=0))
    rec = float(recall_score(y_true_arr, y_pred_arr, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred_arr, zero_division=0))
    cm = confusion_matrix(y_true_arr, y_pred_arr)

    print(f"=== {label} Evaluation Metrics ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    auc = None
    if y_prob is not None:
        y_prob_arr = np.asarray(y_prob).astype(float).flatten()
        if len(np.unique(y_true_arr)) > 1:
            auc = float(roc_auc_score(y_true_arr, y_prob_arr))
            print(f"ROC-AUC  : {auc:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_true_arr, y_pred_arr, target_names=["class_0_non_agri", "class_1_agri"], zero_division=0))

    metrics = {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}
    if auc is not None:
        metrics["roc_auc"] = auc
    return metrics
