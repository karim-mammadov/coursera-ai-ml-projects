# Fashion-MNIST Classification with PyTorch CNN

Final project for **IBM AI Engineering — Course 5: Deep Learning with PyTorch**.

## Overview

This repository implements a Convolutional Neural Network (CNN) with Batch Normalization (`CNN_batch` / `CNNBatch`) in PyTorch to classify grayscale clothing images from the **Fashion-MNIST** dataset (60,000 training images, 10,000 validation images across 10 classes), resized to `16x16`.

## Project Structure

- `FashionMNISTProject-v1.ipynb`: Executed final project Jupyter Notebook containing dataset preprocessing, sample visualizations, `CNN_batch` model training (5 epochs, SGD `lr=0.1`, `CrossEntropyLoss`), and cost/accuracy plots.
- `src/fashion_mnist_cnn.py`: Modular PyTorch implementation (`CNN`, `CNNBatch`, `build_transforms`, `train_one_epoch`, `evaluate_accuracy`).
- `tests/test_fashion_mnist_cnn.py`: Unit tests for transforms, model forward pass shapes, and training/evaluation steps.

## Observed Results (`FashionMNISTProject-v1.ipynb`)

| Epoch | Training Cost | Validation Accuracy |
|------:|--------------:|--------------------:|
| 1 | 297.5644 | 0.8682 |
| 2 | 206.6589 | 0.8733 |
| 3 | 185.2847 | 0.8799 |
| 4 | 172.1005 | 0.8792 |
| 5 | 161.8948 | 0.8816 |

Final validation accuracy: **88.16%** (`0.8816`).

## Running Tests

```bash
python -m pytest -v
```
