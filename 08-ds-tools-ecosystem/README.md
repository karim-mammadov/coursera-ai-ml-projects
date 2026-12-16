# IBM Data Science Course 2: Essential Tools for Data Scientists — Final Project

This repository contains the final assignment notebook (`DataScienceEcosystem.ipynb`) for the IBM Data Science Course 2 (*Essential Tools for Data Scientists: Git, Jupyter & More*).

## Contents

- `DataScienceEcosystem.ipynb` — Executed Jupyter Notebook covering all 10 exercises (Markdown headings, lists, tables, objectives, author details, and Python arithmetic/time-conversion expressions).
- `build_notebook.py` — Script to programmatically generate and execute `DataScienceEcosystem.ipynb` using `nbformat` and `nbclient`.
- `tests/test_notebook.py` — `pytest` suite validating notebook structure, markdown exercises, execution counts, and outputs.

## Run & Test

```bash
python build_notebook.py
pytest -v
```
