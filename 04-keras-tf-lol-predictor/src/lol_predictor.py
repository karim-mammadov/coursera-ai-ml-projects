"""League of Legends match outcome predictor using PyTorch logistic regression."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class DatasetSplit:
    """Container for preprocessed train/test tensors and metadata."""

    X_train: torch.Tensor
    X_test: torch.Tensor
    y_train: torch.Tensor
    y_test: torch.Tensor
    feature_names: List[str]
    scaler: StandardScaler


class LogisticRegressionModel(nn.Module):
    """Binary logistic regression classifier implemented in PyTorch."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.linear(x))


def load_and_preprocess(
    csv_path: str | Path,
    target_col: str = "win",
    test_size: float = 0.2,
    random_state: int = 42,
) -> DatasetSplit:
    """Load CSV data, split train/test, standardize features, and convert to tensors."""
    df = pd.read_csv(csv_path)
    X = df.drop(columns=[target_col])
    y = df[target_col]
    feature_names = list(X.columns)

    X_train_np, X_test_np, y_train_np, y_test_np = train_test_split(
        X.values, y.values, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_np)
    X_test_scaled = scaler.transform(X_test_np)

    X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
    X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_np, dtype=torch.float32).unsqueeze(1)
    y_test_t = torch.tensor(y_test_np, dtype=torch.float32).unsqueeze(1)

    return DatasetSplit(
        X_train=X_train_t,
        X_test=X_test_t,
        y_train=y_train_t,
        y_test=y_test_t,
        feature_names=feature_names,
        scaler=scaler,
    )


def train_model(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    input_dim: int,
    lr: float = 0.01,
    weight_decay: float = 0.0,
    epochs: int = 1000,
    seed: int = 42,
) -> Tuple[LogisticRegressionModel, List[float]]:
    """Train a LogisticRegressionModel with BCELoss and SGD."""
    torch.manual_seed(seed)
    model = LogisticRegressionModel(input_dim)
    criterion = nn.BCELoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)

    losses: List[float] = []
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    return model, losses


def evaluate_model(
    model: LogisticRegressionModel,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
) -> Dict[str, object]:
    """Compute train/test accuracy, probabilities, confusion matrix, ROC, and report."""
    model.eval()
    with torch.no_grad():
        y_pred_train_prob = model(X_train).squeeze(1).numpy()
        y_pred_test_prob = model(X_test).squeeze(1).numpy()

    y_train_np = y_train.squeeze(1).numpy()
    y_test_np = y_test.squeeze(1).numpy()

    y_pred_train = (y_pred_train_prob > 0.5).astype(int)
    y_pred_test = (y_pred_test_prob > 0.5).astype(int)

    train_acc = float(accuracy_score(y_train_np, y_pred_train))
    test_acc = float(accuracy_score(y_test_np, y_pred_test))
    cm = confusion_matrix(y_test_np, y_pred_test)
    fpr, tpr, thresholds = roc_curve(y_test_np, y_pred_test_prob)
    roc_auc = float(roc_auc_score(y_test_np, y_pred_test_prob))
    report = classification_report(y_test_np, y_pred_test, zero_division=0)

    return {
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "confusion_matrix": cm,
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds,
        "roc_auc": roc_auc,
        "classification_report": report,
        "y_pred_test_prob": y_pred_test_prob,
        "y_pred_test": y_pred_test,
    }


def tune_learning_rate(
    split: DatasetSplit,
    learning_rates: Iterable[float] = (0.01, 0.05, 0.1, 0.5),
    epochs: int = 1000,
    weight_decay: float = 0.01,
    seed: int = 42,
) -> Tuple[float, float, Dict[float, float]]:
    """Evaluate candidate learning rates and return (best_lr, best_test_acc, results)."""
    results: Dict[float, float] = {}
    best_lr = 0.0
    best_acc = -1.0

    for lr in learning_rates:
        model, _ = train_model(
            split.X_train,
            split.y_train,
            input_dim=split.X_train.shape[1],
            lr=lr,
            weight_decay=weight_decay,
            epochs=epochs,
            seed=seed,
        )
        metrics = evaluate_model(
            model, split.X_train, split.y_train, split.X_test, split.y_test
        )
        acc = float(metrics["test_accuracy"])
        results[float(lr)] = acc
        if acc > best_acc:
            best_acc = acc
            best_lr = float(lr)

    return best_lr, best_acc, results


def extract_feature_importance(
    model: LogisticRegressionModel, feature_names: List[str]
) -> pd.DataFrame:
    """Return a DataFrame of feature weights sorted by absolute importance."""
    weights = model.linear.weight.detach().numpy().flatten()
    df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": weights,
            "AbsImportance": np.abs(weights),
        }
    )
    return df.sort_values(by="AbsImportance", ascending=False).reset_index(drop=True)
