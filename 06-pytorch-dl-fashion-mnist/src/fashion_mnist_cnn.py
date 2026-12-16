"""PyTorch CNN models and training utilities for Fashion-MNIST classification."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

IMAGE_SIZE = 16

FASHION_MNIST_CLASSES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def build_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Build image preprocessing pipeline: Resize followed by ToTensor."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )


class CNN(nn.Module):
    """Two-layer convolutional neural network for 16x16 grayscale images."""

    def __init__(
        self,
        out_1: int = 16,
        out_2: int = 32,
        number_of_classes: int = 10,
    ) -> None:
        super().__init__()
        self.cnn1 = nn.Conv2d(
            in_channels=1, out_channels=out_1, kernel_size=5, padding=2
        )
        self.maxpool1 = nn.MaxPool2d(kernel_size=2)
        self.cnn2 = nn.Conv2d(
            in_channels=out_1, out_channels=out_2, kernel_size=5, stride=1, padding=2
        )
        self.maxpool2 = nn.MaxPool2d(kernel_size=2)
        self.fc1 = nn.Linear(out_2 * 4 * 4, number_of_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.cnn1(x))
        x = self.maxpool1(x)
        x = torch.relu(self.cnn2(x))
        x = self.maxpool2(x)
        x = x.view(x.size(0), -1)
        return self.fc1(x)


class CNNBatch(nn.Module):
    """Two-layer CNN with Batch Normalization for 16x16 grayscale images."""

    def __init__(
        self,
        out_1: int = 16,
        out_2: int = 32,
        number_of_classes: int = 10,
    ) -> None:
        super().__init__()
        self.cnn1 = nn.Conv2d(
            in_channels=1, out_channels=out_1, kernel_size=5, padding=2
        )
        self.conv1_bn = nn.BatchNorm2d(out_1)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2)

        self.cnn2 = nn.Conv2d(
            in_channels=out_1, out_channels=out_2, kernel_size=5, stride=1, padding=2
        )
        self.conv2_bn = nn.BatchNorm2d(out_2)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2)

        self.fc1 = nn.Linear(out_2 * 4 * 4, number_of_classes)
        self.bn_fc1 = nn.BatchNorm1d(number_of_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool1(torch.relu(self.conv1_bn(self.cnn1(x))))
        x = self.maxpool2(torch.relu(self.conv2_bn(self.cnn2(x))))
        x = x.view(x.size(0), -1)
        return self.bn_fc1(self.fc1(x))


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> float:
    """Run one training epoch and return cumulative loss."""
    model.train()
    total_cost = 0.0
    for x, y in loader:
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_cost += loss.item()
    return total_cost


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, loader: DataLoader) -> float:
    """Evaluate classification accuracy on a DataLoader."""
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        logits = model(x)
        _, predicted = torch.max(logits.data, 1)
        correct += (predicted == y).sum().item()
        total += y.size(0)
    return correct / total if total > 0 else 0.0
