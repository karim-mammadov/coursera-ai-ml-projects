"""Execute all 9 Jupyter notebooks in order with CWD set to the project root."""

from __future__ import annotations

import os
from pathlib import Path
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor


def main() -> None:
    repo_root = Path(__file__).resolve().parent
    os.chdir(repo_root)
    nb_dir = repo_root / "notebooks"
    notebooks = sorted(nb_dir.glob("*.ipynb"))
    ep = ExecutePreprocessor(timeout=600, kernel_name="python3")

    for nb_path in notebooks:
        print(f"=== Executing {nb_path.name} ===")
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = nbformat.read(f, as_version=4)
        ep.preprocess(nb, {"metadata": {"path": str(repo_root)}})
        with open(nb_path, "w", encoding="utf-8") as f:
            nbformat.write(nb, f)
        print(f"=== Completed {nb_path.name} ===")


if __name__ == "__main__":
    main()
