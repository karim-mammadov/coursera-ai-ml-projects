import importlib.util
import json
from pathlib import Path
import pytest

PROJECT_DIR = Path(__file__).resolve().parent


def test_part1_notebook_has_all_tasks_and_outputs():
    nb_path = PROJECT_DIR / "DV0101EN-Final-Assign-Part-1.ipynb"
    assert nb_path.exists(), "Part 1 notebook missing"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])
    markdown_text = "\n".join(
        "".join(c.get("source", []))
        for c in cells
        if c.get("cell_type") == "markdown"
    )
    for task_num in range(1, 10):
        assert f"TASK 1.{task_num}" in markdown_text, f"Missing TASK 1.{task_num}"

    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) >= 10
    executed_cells = [c for c in code_cells if c.get("execution_count") is not None]
    assert len(executed_cells) == len(code_cells), "Some code cells were not executed"
    cells_with_outputs = [c for c in code_cells if c.get("outputs")]
    assert len(cells_with_outputs) >= 10, "Expected at least 10 code cells with outputs"


def test_part2_dash_callbacks():
    script_path = PROJECT_DIR / "DV0101EN-Final-Assign-Part-2.py"
    assert script_path.exists(), "Part 2 script missing"

    spec = importlib.util.spec_from_file_location("part2_app", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod.data.shape == (528, 15)
    assert mod.update_input_container("Yearly Statistics") is False
    assert mod.update_input_container("Recession Period Statistics") is True

    rec_output = mod.update_output_container("Recession Period Statistics", "Select-year")
    assert isinstance(rec_output, list)
    assert len(rec_output) == 2

    yearly_output = mod.update_output_container("Yearly Statistics", 2013)
    assert isinstance(yearly_output, list)
    assert len(yearly_output) == 2
