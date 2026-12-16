"""Unit tests for Fashion-MNIST CNN models and training helpers."""

from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.fashion_mnist_cnn import (
    CNN,
    CNNBatch,
    IMAGE_SIZE,
    build_transforms,
    evaluate_accuracy,
    train_one_epoch,
)


def test_build_transforms_resizes_to_16x16():
    transform = build_transforms(IMAGE_SIZE)
    img = Image.new("L", (28, 28), color=128)
    tensor = transform(img)
    assert tensor.shape == (1, 16, 16)
    assert tensor.dtype == torch.float32


def test_cnn_forward_shape():
    model = CNN(out_1=16, out_2=32, number_of_classes=10)
    batch = torch.randn(8, 1, 16, 16)
    out = model(batch)
    assert out.shape == (8, 10)


def test_cnn_batch_forward_shape():
    model = CNNBatch(out_1=16, out_2=32, number_of_classes=10)
    batch = torch.randn(8, 1, 16, 16)
    out = model(batch)
    assert out.shape == (8, 10)


def test_train_and_evaluate_synthetic_step():
    torch.manual_seed(0)
    x = torch.randn(16, 1, 16, 16)
    y = torch.randint(0, 10, (16,))
    loader = DataLoader(TensorDataset(x, y), batch_size=8)

    model = CNNBatch(out_1=16, out_2=32, number_of_classes=10)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    cost = train_one_epoch(model, loader, criterion, optimizer)
    acc = evaluate_accuracy(model, loader)
    assert cost > 0.0
    assert 0.0 <= acc <= 1.0
