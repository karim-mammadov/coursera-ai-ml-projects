"""Unit tests for the League of Legends PyTorch logistic regression pipeline."""

from pathlib import Path
import tempfile
import unittest

import torch

from src.lol_predictor import (
    LogisticRegressionModel,
    evaluate_model,
    extract_feature_importance,
    load_and_preprocess,
    train_model,
    tune_learning_rate,
)

DATA_PATH = Path(__file__).resolve().parent.parent / "league_of_legends_data_large.csv"


class TestLoLPredictor(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.split = load_and_preprocess(DATA_PATH)

    def test_load_and_preprocess_shapes_and_types(self) -> None:
        self.assertEqual(self.split.X_train.dtype, torch.float32)
        self.assertEqual(self.split.X_test.dtype, torch.float32)
        self.assertEqual(self.split.y_train.dtype, torch.float32)
        self.assertEqual(self.split.X_train.shape, (800, 8))
        self.assertEqual(self.split.X_test.shape, (200, 8))
        self.assertEqual(self.split.y_train.shape, (800, 1))
        self.assertEqual(self.split.y_test.shape, (200, 1))

    def test_model_output_probabilities(self) -> None:
        model = LogisticRegressionModel(input_dim=8)
        out = model(self.split.X_test)
        self.assertEqual(out.shape, (200, 1))
        self.assertTrue(torch.all(out >= 0.0) and torch.all(out <= 1.0))

    def test_training_and_evaluation(self) -> None:
        model, losses = train_model(
            self.split.X_train,
            self.split.y_train,
            input_dim=8,
            lr=0.01,
            weight_decay=0.01,
            epochs=200,
        )
        self.assertLess(losses[-1], losses[0])
        metrics = evaluate_model(
            model,
            self.split.X_train,
            self.split.y_train,
            self.split.X_test,
            self.split.y_test,
        )
        self.assertIn("confusion_matrix", metrics)
        self.assertGreaterEqual(metrics["roc_auc"], 0.0)
        self.assertLessEqual(metrics["roc_auc"], 1.0)

    def test_save_and_load_roundtrip(self) -> None:
        model, _ = train_model(
            self.split.X_train, self.split.y_train, input_dim=8, epochs=50
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "lol_model.pth"
            torch.save(model.state_dict(), ckpt)
            loaded = LogisticRegressionModel(input_dim=8)
            loaded.load_state_dict(torch.load(ckpt, weights_only=True))
            loaded.eval()
            with torch.no_grad():
                self.assertTrue(
                    torch.allclose(model(self.split.X_test), loaded(self.split.X_test))
                )

    def test_hyperparameter_tuning_and_feature_importance(self) -> None:
        best_lr, best_acc, results = tune_learning_rate(
            self.split, learning_rates=[0.01, 0.05, 0.1], epochs=100
        )
        self.assertIn(best_lr, results)
        self.assertGreater(best_acc, 0.0)
        model, _ = train_model(
            self.split.X_train, self.split.y_train, input_dim=8, lr=best_lr, epochs=100
        )
        imp_df = extract_feature_importance(model, self.split.feature_names)
        self.assertEqual(len(imp_df), 8)


if __name__ == "__main__":
    unittest.main()
