"""Unit tests for the League of Legends PyTorch Logistic Regression Predictor."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from lol_predictor import (  # noqa: E402
    LogisticRegressionModel,
    compute_evaluation_metrics,
    evaluate_accuracy,
    extract_feature_importance,
    load_and_preprocess_data,
    train_logistic_regression,
    tune_learning_rate,
)

DATASET_PATH = (
    Path(__file__).resolve().parent.parent / "league_of_legends_data_large.csv"
)


def test_load_and_preprocess_data_shapes_and_scaling() -> None:
    X_train, X_test, y_train, y_test, feature_names, _ = load_and_preprocess_data(
        DATASET_PATH
    )
    assert X_train.shape == (800, 8)
    assert X_test.shape == (200, 8)
    assert y_train.shape == (800, 1)
    assert y_test.shape == (200, 1)
    assert len(feature_names) == 8
    assert torch.allclose(X_train.mean(dim=0), torch.zeros(8), atol=1e-5)


def test_model_forward_outputs_probabilities() -> None:
    model = LogisticRegressionModel(input_dim=8)
    x = torch.randn(16, 8)
    out = model(x)
    assert out.shape == (16, 1)
    assert torch.all((out > 0.0) & (out < 1.0))


def test_training_decreases_loss_and_supports_l2_and_save_load(
    tmp_path: Path,
) -> None:
    X_train, X_test, y_train, y_test, feature_names, _ = load_and_preprocess_data(
        DATASET_PATH
    )
    model, losses = train_logistic_regression(
        X_train, y_train, epochs=200, lr=0.05, weight_decay=0.01, seed=42, log_every=0
    )
    assert losses[-1] < losses[0]

    acc_before, probs_before = evaluate_accuracy(model, X_test, y_test)
    assert 0.0 <= acc_before <= 1.0

    ckpt = tmp_path / "lol_model.pth"
    torch.save(model.state_dict(), ckpt)

    reloaded = LogisticRegressionModel(X_train.shape[1])
    reloaded.load_state_dict(torch.load(ckpt, weights_only=True))
    acc_after, probs_after = evaluate_accuracy(reloaded, X_test, y_test)

    assert acc_after == pytest.approx(acc_before)
    assert torch.allclose(probs_after, probs_before)

    metrics = compute_evaluation_metrics(y_test, probs_after)
    assert metrics["confusion_matrix"].shape == (2, 2)
    assert 0.0 <= metrics["roc_auc"] <= 1.0

    fi = extract_feature_importance(reloaded, feature_names)
    assert list(fi.columns) == ["Feature", "Importance"]
    assert len(fi) == 8


def test_tune_learning_rate_returns_valid_candidate() -> None:
    X_train, X_test, y_train, y_test, _, _ = load_and_preprocess_data(DATASET_PATH)
    best_lr, best_acc, results = tune_learning_rate(
        X_train,
        y_train,
        X_test,
        y_test,
        learning_rates=(0.01, 0.05, 0.1),
        epochs=100,
        seed=42,
    )
    assert best_lr in (0.01, 0.05, 0.1)
    assert best_acc == results[best_lr]
