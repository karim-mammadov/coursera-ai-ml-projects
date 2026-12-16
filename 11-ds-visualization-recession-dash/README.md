# Data Visualization with Python: Historical Automobile Sales Analysis & Interactive Dashboard

IBM Data Science Professional Certificate — Course 8 Final Project (`python-for-data-visualization`).

## Overview

This project analyzes historical automobile sales data for XYZ Automotives to uncover trends and consumer purchasing behavior across recession and non-recession periods.

## Project Structure

- `DV0101EN-Final-Assign-Part-1.ipynb` — Part 1: Static and geospatial visualizations using Matplotlib, Seaborn, and Folium (Tasks 1.1–1.9).
- `DV0101EN-Final-Assign-Part-2.py` — Part 2: Interactive Plotly & Dash dashboard with Recession Period Statistics and Yearly Statistics views (Tasks 2.1–2.6).
- `test_project.py` — Automated verification tests for dataset loading, notebook structure/execution, and Dash app callbacks.
- `RecessionReportgraphs.png` — Screenshot of the Dash dashboard displaying Recession Period Statistics.
- `YearlyReportgraphs.png` — Screenshot of the Dash dashboard displaying Yearly Statistics.
- `requirements.txt` — Python dependencies.

## Setup & Usage

```bash
pip install -r requirements.txt
```

### Run the Dash Dashboard

```bash
python DV0101EN-Final-Assign-Part-2.py
```

Then open `http://127.0.0.1:8050` in your browser.

### Run Tests

```bash
pytest test_project.py -v
```
