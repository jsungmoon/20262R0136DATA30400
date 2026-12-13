import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
data = root / "final-project-data"
sys.path.insert(0, str(data))
notebook = data / "ltr-distilbert.ipynb"
scope = {"__name__": "__main__"}
for index, cell in enumerate(json.loads(notebook.read_text(encoding="utf-8"))["cells"]):
    if cell["cell_type"] == "code":
        source = "".join(cell["source"])
        exec(compile(source, f"{notebook.name}:cell-{index}", "exec"), scope)
