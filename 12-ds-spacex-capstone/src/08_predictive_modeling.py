"""Module 8: Predictive Analysis & Classification Modeling."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUT_DIR = ROOT_DIR / "outputs"
CHARTS_DIR = OUT_DIR / "charts"


def train_and_evaluate_models() -> dict:
    """Train Logistic Regression, SVM, Decision Tree, and KNN with GridSearchCV(cv=10)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    df_y = pd.read_csv(DATA_DIR / "dataset_part_2_wrangled.csv")
    X = pd.read_csv(DATA_DIR / "dataset_part_3_features.csv").to_numpy()
    Y = df_y["Class"].to_numpy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, Y_train, Y_test = train_test_split(
        X_scaled, Y, test_size=0.2, random_state=2
    )

    configs = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000),
            {"C": [0.01, 0.1, 1], "penalty": ["l2"], "solver": ["lbfgs"]},
        ),
        "SVM": (
            SVC(),
            {
                "kernel": ["linear", "rbf", "poly", "sigmoid"],
                "C": np.logspace(-3, 3, 5).tolist(),
                "gamma": np.logspace(-3, 3, 5).tolist(),
            },
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=2),
            {
                "criterion": ["gini", "entropy"],
                "splitter": ["best", "random"],
                "max_depth": [2 * n for n in range(1, 10)],
                "max_features": ["sqrt"],
                "min_samples_leaf": [1, 2, 4],
                "min_samples_split": [2, 5, 10],
            },
        ),
        "KNN": (
            KNeighborsClassifier(),
            {
                "n_neighbors": list(range(1, 11)),
                "algorithm": ["auto", "ball_tree", "kd_tree", "brute"],
                "p": [1, 2],
            },
        ),
    }

    results = {}
    best_name = None
    best_score = -1.0
    best_cm = None

    for name, (estimator, grid) in configs.items():
        gs = GridSearchCV(estimator, grid, cv=10, n_jobs=-1)
        gs.fit(X_train, Y_train)
        preds = gs.predict(X_test)
        test_acc = float(accuracy_score(Y_test, preds))
        cv_acc = float(gs.best_score_)
        cm = confusion_matrix(Y_test, preds)
        results[name] = {
            "cv_accuracy": round(cv_acc, 4),
            "test_accuracy": round(test_acc, 4),
            "precision": round(float(precision_score(Y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(Y_test, preds, zero_division=0)), 4),
            "f1_score": round(float(f1_score(Y_test, preds, zero_division=0)), 4),
            "best_params": gs.best_params_,
            "confusion_matrix": cm.tolist(),
        }
        print(
            f"{name:22s} | CV Acc: {cv_acc:.4f} | Test Acc: {test_acc:.4f} | "
            f"F1: {results[name]['f1_score']:.4f}"
        )
        if (test_acc, cv_acc) > (best_score, results.get(best_name, {}).get("cv_accuracy", -1.0)):
            best_score = test_acc
            best_name = name
            best_cm = cm

    summary = {
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "best_model": best_name,
        "models": results,
    }
    (OUT_DIR / "model_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # Chart 1: Model Accuracy Comparison
    names = list(results.keys())
    cv_scores = [results[n]["cv_accuracy"] * 100 for n in names]
    test_scores = [results[n]["test_accuracy"] * 100 for n in names]
    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=200)
    b1 = ax.bar(x - width / 2, cv_scores, width, label="10-Fold CV Accuracy (%)", color="#1F77B4")
    b2 = ax.bar(x + width / 2, test_scores, width, label="Test Set Accuracy (%)", color="#2CA02C")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(
            f"{h:.1f}%",
            (bar.get_x() + bar.get_width() / 2, h),
            ha="center", va="bottom", fontsize=8.5, fontweight="bold", xytext=(0, 3),
            textcoords="offset points",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Classification Model Performance Comparison (CV vs. Test)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "10_model_accuracy_comparison.png")
    plt.close(fig)

    # Chart 2: Best Model Confusion Matrix
    fig, ax = plt.subplots(figsize=(5.5, 4.6), dpi=200)
    sns.heatmap(
        best_cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Did Not Land (0)", "Landed (1)"],
        yticklabels=["Did Not Land (0)", "Landed (1)"],
        ax=ax,
        annot_kws={"size": 14, "weight": "bold"},
    )
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title(f"Confusion Matrix — {best_name} (Test Acc: {best_score:.2%})", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "11_best_model_confusion_matrix.png")
    plt.close(fig)

    return summary


if __name__ == "__main__":
    train_and_evaluate_models()
