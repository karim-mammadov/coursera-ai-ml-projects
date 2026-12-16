"""PyTorch Logistic Regression Match Predictor for League of Legends."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_URL = (
    "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
    "rk7VDaPjMp1h5VXS-cUyMg/league-of-legends-data-large.csv"
)


class LogisticRegressionModel(nn.Module):
    """Binary logistic regression classifier implemented with PyTorch."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute predicted win probabilities in (0, 1)."""
        return torch.sigmoid(self.linear(x))


def load_and_preprocess_data(
    csv_path: str | Path = DATA_URL,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    list[str],
    StandardScaler,
]:
    """Load CSV, split into train/test sets, standardize features, and return tensors."""
    data = pd.read_csv(csv_path)
    X = data.drop("win", axis=1)
    y = data["win"]
    feature_names = list(X.columns)

    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    X_train = torch.tensor(X_train_scaled, dtype=torch.float32)
    X_test = torch.tensor(X_test_scaled, dtype=torch.float32)
    y_train = torch.tensor(y_train_raw.values, dtype=torch.float32).unsqueeze(1)
    y_test = torch.tensor(y_test_raw.values, dtype=torch.float32).unsqueeze(1)

    return X_train, X_test, y_train, y_test, feature_names, scaler


def evaluate_accuracy(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    threshold: float = 0.5,
) -> tuple[float, torch.Tensor]:
    """Evaluate binary classification accuracy and return (accuracy, probabilities)."""
    model.eval()
    with torch.no_grad():
        probs = model(X)
        preds = (probs >= threshold).float()
        accuracy = (preds.eq(y).sum().item()) / y.size(0)
    return accuracy, probs


def train_logistic_regression(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    epochs: int = 1000,
    lr: float = 0.01,
    weight_decay: float = 0.0,
    seed: int | None = 42,
    log_every: int = 100,
) -> tuple[LogisticRegressionModel, list[float]]:
    """Train a LogisticRegressionModel with SGD and BCELoss."""
    if seed is not None:
        torch.manual_seed(seed)

    model = LogisticRegressionModel(X_train.shape[1])
    criterion = nn.BCELoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)

    losses: list[float] = []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if log_every > 0 and epoch % log_every == 0:
            print(f"Epoch [{epoch}/{epochs}], Loss: {loss.item():.4f}")

    return model, losses


def tune_learning_rate(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    learning_rates: Iterable[float] = (0.01, 0.05, 0.1),
    epochs: int = 1000,
    seed: int = 42,
) -> tuple[float, float, dict[float, float]]:
    """Train a fresh model for each learning rate and return best (lr, acc, results)."""
    results: dict[float, float] = {}
    for lr in learning_rates:
        model, _ = train_logistic_regression(
            X_train, y_train, epochs=epochs, lr=lr, seed=seed, log_every=0
        )
        test_acc, _ = evaluate_accuracy(model, X_test, y_test)
        results[lr] = test_acc

    best_lr = max(results, key=lambda k: results[k])
    return best_lr, results[best_lr], results


def extract_feature_importance(
    model: LogisticRegressionModel, feature_names: list[str]
) -> pd.DataFrame:
    """Return a DataFrame of features sorted by descending absolute weight."""
    weights = model.linear.weight.data.cpu().numpy().flatten()
    df = pd.DataFrame({"Feature": feature_names, "Importance": weights})
    df["AbsImportance"] = np.abs(df["Importance"])
    df = df.sort_values(by="AbsImportance", ascending=False).drop(
        columns=["AbsImportance"]
    )
    return df.reset_index(drop=True)


def compute_evaluation_metrics(
    y_true: torch.Tensor, y_probs: torch.Tensor, threshold: float = 0.5
) -> dict[str, object]:
    """Compute confusion matrix, classification report, ROC curve, and AUC."""
    y_true_np = y_true.cpu().numpy().ravel()
    y_probs_np = y_probs.cpu().numpy().ravel()
    y_pred_np = (y_probs_np >= threshold).astype(float)

    cm = confusion_matrix(y_true_np, y_pred_np)
    report = classification_report(
        y_true_np, y_pred_np, target_names=["Loss", "Win"], zero_division=0
    )
    fpr, tpr, thresholds = roc_curve(y_true_np, y_probs_np)
    roc_auc = auc(fpr, tpr)

    return {
        "confusion_matrix": cm,
        "classification_report": report,
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds,
        "roc_auc": roc_auc,
    }
