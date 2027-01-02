"""Validate self-contained notebook definitions and execute Python code cells without credentials."""
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1] / "kaggle"
OWNER = "maryamali2965"

for metadata_path in sorted(ROOT.glob("*/kernel-metadata.json")):
    folder = metadata_path.parent
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not re.fullmatch(r"[a-z0-9-]+", folder.name):
        raise ValueError(f"Invalid directory name: {folder.name}")
    if metadata["id"] != f"{OWNER}/{folder.name}":
        raise ValueError(f"Unexpected publication target: {metadata['id']}")
    notebook_path = folder / metadata["code_file"]
    if notebook_path.parent != folder or notebook_path.suffix != ".ipynb":
        raise ValueError("Notebook must be a local .ipynb file")
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    if notebook["nbformat"] != 4:
        raise ValueError("Expected Jupyter notebook format 4")
    namespace = {"__name__": "__main__"}
    count = 0
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            exec(compile(source, f"{notebook_path.name}:cell{count + 1}", "exec"), namespace)
            count += 1
    if not count:
        raise ValueError("Notebook must contain executable code")
    print(f"Validated and executed {count} code cells in {metadata['id']}")
