# League of Legends Match Predictor (PyTorch)

Final Project for IBM AI Engineering Course 4 (**Introduction to Neural Networks and PyTorch**).

This project implements a binary logistic regression classifier in PyTorch to predict League of Legends match outcomes (`win`: 0 or 1) from 8 in-game statistics (`kills`, `deaths`, `assists`, `gold_earned`, `cs`, `wards_placed`, `wards_killed`, `damage_dealt`).

## Project Structure

- `Final_Project_League_of_Legends_Match_Predictor.ipynb` — Complete executed Jupyter notebook covering Exercises 1–8 (data preprocessing, PyTorch `LogisticRegressionModel`, training loop, L2 regularization with `weight_decay`, confusion matrix & ROC/AUC visualization, model save/load, learning-rate tuning, and feature importance analysis).
- `src/lol_predictor.py` — Reusable PyTorch model, preprocessing, training, evaluation, tuning, and feature-importance module.
- `tests/test_lol_predictor.py` — `pytest` unit test suite.
- `league_of_legends_data_large.csv` — Match dataset (1,000 samples, 9 columns).

## Observed Results

- **Unit Tests (`pytest -v`)**: `4 passed`
- **Baseline Model (`SGD(lr=0.01)`, 1000 epochs)**: Training Accuracy `53.62%`, Test Accuracy `49.00%`
- **L2 Regularized Model (`SGD(lr=0.01, weight_decay=0.01)`, 1000 epochs)**: Training Accuracy `53.50%`, Test Accuracy `49.50%`, ROC AUC `0.49`
- **Hyperparameter Tuning (100 epochs)**: `lr=0.01` achieved `50.00%` (best), `lr=0.05` achieved `49.00%`, `lr=0.1` achieved `49.50%`
- **Top 3 Most Important Features**: `gold_earned`, `kills`, `wards_placed`

## Running Locally

```bash
pip install torch pandas scikit-learn matplotlib pytest
pytest -v
```
