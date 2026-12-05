"""Reproduce the whole project: execute notebooks 01-07 in order (results land in reports/)."""
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"
for nb_path in sorted(NB_DIR.glob("0*.ipynb")):
    print("running", nb_path.name, flush=True)
    nb = nbformat.read(nb_path, as_version=4)
    NotebookClient(nb, timeout=7200, kernel_name="python3", resources={"metadata": {"path": str(NB_DIR)}}).execute()
    nbformat.write(nb, nb_path)
print("done")
