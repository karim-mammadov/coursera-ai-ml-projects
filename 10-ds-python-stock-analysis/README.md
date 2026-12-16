# Analyzing Historical Stock/Revenue Data and Building a Dashboard

Final project for IBM Data Science Course 5 (*Python Project for Data Science*).

## Overview

This project extracts historical stock price data using `yfinance` and quarterly revenue data via web scraping (`requests` + `BeautifulSoup`), cleans the datasets with `pandas`, and builds interactive two-panel Plotly dashboards for **Tesla (TSLA)** and **GameStop (GME)**.

## Project Structure

- `Final_Assignment.ipynb` — Executed Jupyter Notebook containing all 6 exercises and dashboard visualizations.
- `src/stock_analysis.py` — Reusable data extraction, HTML revenue parsing, and Plotly dashboard helpers.
- `tests/test_stock_analysis.py` — Unit tests for revenue parsing and graph construction.
- `requirements.txt` — Python dependencies.

## Running Tests

```bash
pytest -v
```
