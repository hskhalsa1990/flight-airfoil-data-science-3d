"""Run the code cells of the solution notebooks and report the first error in each.

    python check_notebooks.py
"""
import contextlib
import io
import json
import os
import shutil
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def run(path):
    ns = {"display": print}
    for n, cell in enumerate(json.loads(path.read_text(encoding="utf-8"))["cells"]):
        if cell["cell_type"] != "code":
            continue
        code = "".join(l for l in cell["source"] if not l.lstrip().startswith(("%", "!")))
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                exec(code, ns)
        except Exception as e:
            return f"cell {n}: {type(e).__name__}: {e}"
        plt.close("all")
    return "OK"


if __name__ == "__main__":
    # Work on a copy, because notebooks write files into data/.
    with tempfile.TemporaryDirectory() as tmp:
        for f in [*ROOT.glob("*.csv"), *ROOT.glob("*.dat")]:
            shutil.copy(f, tmp)
        os.chdir(tmp)
        for nb in sorted(ROOT.glob("*_solution.ipynb")):
            print(nb.name, "->", run(nb))
        os.chdir(ROOT)
