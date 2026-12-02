"""
Build notebooks/*.ipynb from the jupytext "percent" sources in nb_src/.

The .py sources are the files to edit (they diff cleanly in git); the
notebooks are generated from them. By default the notebooks are written
without outputs. With --execute, each notebook is run (CAMELS-NZ needed for
lessons 06, 07 and 09 to 11) and saved with its outputs, so figures show on
GitHub.

Usage (from the repository root):
    python tools/build_notebooks.py [--execute] [name_filter]
"""

import sys
import time
from pathlib import Path

import jupytext
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "nb_src"
OUT = ROOT / "notebooks"
KERNEL = {"display_name": "Python 3", "language": "python", "name": "python3"}


def build(path: Path, execute: bool) -> None:
    nb = jupytext.reads(path.read_text(encoding="utf-8"), fmt="py:percent")
    nb.metadata = {"kernelspec": KERNEL, "language_info": {"name": "python"}}
    nb = nbformat.from_dict(nb)
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    if execute:
        NotebookClient(nb, timeout=1800, kernel_name="python3",
                       resources={"metadata": {"path": str(OUT)}}).execute()
    nbformat.write(nb, OUT / f"{path.stem}.ipynb")
    print(f"{path.name:40s} {'executed' if execute else 'built'} in {time.time() - t0:6.1f} s")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    execute = "--execute" in sys.argv
    filt = args[0] if args else ""
    for p in sorted(SRC.glob("*.py")):
        if filt in p.name:
            build(p, execute)
