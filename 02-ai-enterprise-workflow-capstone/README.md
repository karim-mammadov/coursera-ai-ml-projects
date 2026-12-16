# IBM AI Enterprise Workflow Capstone — Revenue Forecasting Service

End-to-end production machine learning solution implementing automated data ingestion, exploratory data analysis (EDA), baseline vs. multi-model comparison, performance monitoring, isolated unit testing, a Flask REST API, and Docker containerization.

## Project Structure

- `ingest.py` — Automated data ingestion script/functions (`ingest_data`, `load_ts`) generating standardized raw and per-country + `all` time-series datasets.
- `train_evaluate.py` — Runs EDA visualizations and compares a Baseline (`DummyRegressor`) against Ridge Regression, Random Forest, and Gradient Boosting (`figures/`).
- `model.py` — Training, loading, and inference (`model_train`, `model_load`, `model_predict`) supporting both specific countries (e.g., `united_kingdom`, `germany`, `eire`) and `all` countries combined.
- `logger.py` — Training and prediction logging (`update_train_log`, `update_predict_log`) with performance monitoring (`get_performance_metrics`).
- `app.py` — Flask API exposing `/health`, `/train`, `/predict`, and `/logs` endpoints.
- `tests/` — Isolated unit tests for API (`test_api.py`), model (`test_model.py`), and logging (`test_logger.py`) using temporary directories so production models and logs are never modified.
- `run_tests.py` — Single script to execute all unit tests.
- `Dockerfile` — Containerized deployment image.

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Automated Data Ingestion & EDA / Model Comparison
```bash
python ingest.py
python train_evaluate.py
```

### 3. Run All Unit Tests (Single Script)
```bash
python run_tests.py
```

### 4. Start the Flask API
```bash
python app.py
```

Example requests:
```bash
# Health check
curl http://localhost:8080/health

# Predict for all countries combined
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{"country": "all", "year": 2019, "month": 6, "day": 15}'

# Predict for a specific country
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{"country": "united_kingdom", "year": 2019, "month": 6, "day": 15}'

# Performance monitoring & logs
curl http://localhost:8080/logs/predict
```

### 5. Build and Run with Docker
```bash
docker build -t ibm-ai-workflow-capstone .
docker run -p 8080:8080 ibm-ai-workflow-capstone
```

## Visualizations

- `figures/eda_revenue_by_country.png` — Total revenue breakdown by country.
- `figures/eda_monthly_trend.png` — Monthly revenue time-series trend.
- `figures/model_vs_baseline_comparison.png` — Baseline vs. Ridge, Random Forest, and Gradient Boosting comparison.
