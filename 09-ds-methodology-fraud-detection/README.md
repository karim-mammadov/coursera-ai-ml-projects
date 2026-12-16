# IBM Data Science Methodology — Final Project (CRISP-DM: Credit Card Fraud Detection)

This repository implements a complete end-to-end **CRISP-DM Data Science Methodology** project for the **Credit Cards** domain: real-time credit card fraud detection.

## Project Structure

- `src/fraud_methodology.py`: Modular Python implementation covering Data Collection, Data Understanding, Data Preparation, Modeling (Logistic Regression & Random Forest), and Evaluation.
- `notebooks/crisp_dm_credit_card_fraud.ipynb`: Executed Jupyter Notebook walking through all CRISP-DM stages with code, diagnostics, and evaluation metrics.
- `tests/test_methodology.py`: `pytest` unit test suite verifying every stage of the pipeline.
- `requirements.txt`: Python dependencies.

## CRISP-DM Stages Covered

1. **Business Understanding**: Reduce financial losses from fraudulent credit card transactions while minimizing false declines for legitimate cardholders.
   - *Data Question*: Can we accurately predict whether a credit card transaction is fraudulent in real time based on transaction amount, time of day, distance from home, merchant risk category, foreign transaction status, and recent 24-hour velocity?
2. **Analytic Approach**: Supervised binary classification with probability calibration and class-imbalance handling (`class_weight="balanced"`).
3. **Data Requirements**: Labeled historical transaction records containing amount, timestamp/hour, distance from home, foreign flag, high-risk merchant flag, 24h velocity, and `is_fraud` label.
4. **Data Collection**: Simulated extraction from payment processor transaction logs (`collect_credit_card_data`).
5. **Data Understanding & Preparation**: Missing-value auditing, duplicate detection, negative-amount filtering, median imputation, stratified 80/20 train/test split, and feature standardization (`understand_data`, `prepare_data`).
6. **Modeling**: Baseline **Logistic Regression** and ensemble **Random Forest** classifiers (`train_models`).
7. **Evaluation**: ROC-AUC, Precision-Recall AUC (PR-AUC), Precision, Recall, F1-score, and Confusion Matrix (`evaluate_model`).

## Running Locally

```bash
pip install -r requirements.txt
pytest -v
```
