"""Build and execute DataScienceEcosystem.ipynb for IBM Data Science Course 2."""

from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient


def create_notebook() -> nbf.NotebookNode:
    """Create the DataScienceEcosystem notebook with all 10 exercises."""
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {
        "name": "python",
        "version": "3.12",
    }

    cells = [
        # Exercise 2: Title
        nbf.v4.new_markdown_cell("# Data Science Tools and Ecosystem"),
        # Exercise 3: Introduction
        nbf.v4.new_markdown_cell(
            "In this notebook, Data Science Tools and Ecosystem are summarized."
        ),
        # Objectives (Exercise 9/10)
        nbf.v4.new_markdown_cell(
            "**Objectives:**\n"
            "- List popular languages for Data Science\n"
            "- List commonly used libraries for Data Science\n"
            "- Create a table of Data Science tools\n"
            "- Evaluate arithmetic expressions in Python\n"
            "- Convert minutes to hours using Python"
        ),
        # Exercise 4: Popular languages
        nbf.v4.new_markdown_cell(
            "Some of the popular languages that Data Scientists use are:\n"
            "1. Python\n"
            "2. R\n"
            "3. SQL\n"
            "4. Julia\n"
            "5. Scala"
        ),
        # Exercise 5: Commonly used libraries
        nbf.v4.new_markdown_cell(
            "Some of the commonly used libraries used by Data Scientists include:\n"
            "1. Pandas\n"
            "2. NumPy\n"
            "3. Matplotlib\n"
            "4. Scikit-learn\n"
            "5. TensorFlow"
        ),
        # Exercise 6: Data Science Tools table
        nbf.v4.new_markdown_cell(
            "| Data Science Tools |\n"
            "| --- |\n"
            "| Jupyter Notebook |\n"
            "| RStudio |\n"
            "| Apache Zeppelin |"
        ),
        # Exercise 7: Arithmetic expressions intro
        nbf.v4.new_markdown_cell(
            "### Below are a few examples of evaluating arithmetic expressions in Python"
        ),
        # Exercise 8: Multiply and add integers
        nbf.v4.new_code_cell(
            "# This is a simple arithmetic expression to multiply then add integers\n"
            "(3 * 4) + 5"
        ),
        # Exercise 9: Convert minutes to hours
        nbf.v4.new_code_cell(
            "# This will convert 200 minutes to hours by dividing by 60\n"
            "200 / 60"
        ),
        # Exercise 10: Author
        nbf.v4.new_markdown_cell("## Author\nKarim Mammadov"),
    ]

    nb["cells"] = cells
    return nb


def main() -> None:
    """Create, execute, and save DataScienceEcosystem.ipynb."""
    output_path = Path(__file__).parent / "DataScienceEcosystem.ipynb"
    nb = create_notebook()
    client = NotebookClient(nb, timeout=60, kernel_name="python3")
    client.execute()
    with output_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Executed and saved {output_path}")


if __name__ == "__main__":
    main()
