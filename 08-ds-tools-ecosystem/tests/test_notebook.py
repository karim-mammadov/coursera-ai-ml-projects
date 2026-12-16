"""Unit tests for DataScienceEcosystem.ipynb."""

from pathlib import Path
import nbformat


NOTEBOOK_PATH = Path(__file__).resolve().parent.parent / "DataScienceEcosystem.ipynb"


def load_notebook():
    """Load the executed Jupyter notebook."""
    assert NOTEBOOK_PATH.exists(), f"Missing notebook at {NOTEBOOK_PATH}"
    with NOTEBOOK_PATH.open("r", encoding="utf-8") as f:
        return nbformat.read(f, as_version=4)


def test_markdown_sections_present():
    """Verify all required markdown exercises are present."""
    nb = load_notebook()
    markdown_text = "\n\n".join(
        cell.source for cell in nb.cells if cell.cell_type == "markdown"
    )
    assert "# Data Science Tools and Ecosystem" in markdown_text
    assert "Data Science Tools and Ecosystem are summarized" in markdown_text
    assert "**Objectives:**" in markdown_text
    assert "1. Python" in markdown_text
    assert "1. Pandas" in markdown_text
    assert "| Data Science Tools |" in markdown_text
    assert "| Jupyter Notebook |" in markdown_text
    assert "### Below are a few examples of evaluating arithmetic expressions in Python" in markdown_text
    assert "## Author" in markdown_text


def test_code_cells_executed_with_expected_outputs():
    """Verify all code cells are executed and return expected results."""
    nb = load_notebook()
    code_cells = [cell for cell in nb.cells if cell.cell_type == "code"]
    assert len(code_cells) == 2

    for cell in code_cells:
        assert cell.execution_count is not None
        assert len(cell.outputs) > 0

    first_out = code_cells[0].outputs[0]["data"]["text/plain"]
    second_out = code_cells[1].outputs[0]["data"]["text/plain"]
    assert first_out == "17"
    assert float(second_out) == 200 / 60
