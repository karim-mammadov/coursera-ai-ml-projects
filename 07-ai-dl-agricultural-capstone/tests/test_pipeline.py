"""Unit tests for dataset generation and evaluation utilities."""

from pathlib import Path
import numpy as np
from PIL import Image

from src.dataset_generator import ensure_dataset
from src.metrics_utils import print_metrics


def test_ensure_dataset_creates_expected_structure(tmp_path: Path) -> None:
    ds_dir = ensure_dataset(base_dir=tmp_path / "images_dataSAT", samples_per_class=10, seed=123)
    non_agri = sorted((ds_dir / "class_0_non_agri").glob("*.png"))
    agri = sorted((ds_dir / "class_1_agri").glob("*.png"))
    assert len(non_agri) == 10
    assert len(agri) == 10

    sample = np.array(Image.open(agri[0]))
    assert sample.shape == (64, 64, 3)


def test_print_metrics_returns_expected_keys() -> None:
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]
    y_prob = [0.1, 0.6, 0.8, 0.9]
    result = print_metrics(y_true, y_pred, y_prob=y_prob, label="UnitTestModel")
    assert result["accuracy"] == 0.75
    assert result["recall"] == 1.0
    assert "roc_auc" in result
