# League of Legends Match Predictor (IBM AI Engineering Final Project)

A PyTorch logistic regression pipeline predicting League of Legends match outcomes (`win`) from in-game statistics (`kills`, `deaths`, `assists`, `gold_earned`, `cs`, `wards_placed`, `wards_killed`, `damage_dealt`).

## Project Structure

- `Final_Project_League_of_Legends_Match_Predictor.ipynb` — Executed Jupyter Notebook covering Exercises 1–8 (data preprocessing, PyTorch logistic regression, training, L2 regularization, confusion matrix & ROC curve visualization, model save/load, learning-rate hyperparameter tuning, and feature importance).
- `src/lol_predictor.py` — Modular PyTorch implementation (`LogisticRegressionModel`, preprocessing, training, evaluation, tuning, feature importance).
- `tests/test_lol_predictor.py` — Unit tests for preprocessing, model forward pass, training convergence, save/load round-trip, hyperparameter tuning, and feature importance.
- `league_of_legends_data_large.csv` — Dataset (1,000 matches, 8 features + `win` target).

## Running Tests & Executing the Notebook

```bash
python -m unittest discover -s tests -v
jupyter nbconvert --to notebook --execute --inplace Final_Project_League_of_Legends_Match_Predictor.ipynb
```
