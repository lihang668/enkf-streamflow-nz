"""
Execute every notebook in notebooks/ (in memory, files unchanged) and report pass or fail.

Use it after changing the package, to make sure the notebooks still run.
Lessons 06, 07 and 09 to 11 need the CAMELS-NZ zips (see README, "Data").

Usage (from the repository root):   python tools/check_notebooks.py [name_filter]
"""

import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
filt = sys.argv[1] if len(sys.argv) > 1 else ""
ok = True
for p in sorted((ROOT / "notebooks").glob("*.ipynb")):
    if filt not in p.name:
        continue
    nb = nbformat.read(p, as_version=4)
    t0 = time.time()
    try:
        NotebookClient(nb, timeout=1800, kernel_name="python3",
                       resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
        print(f"PASS {p.name:40s} {time.time() - t0:6.1f} s")
    except Exception as e:  # noqa: BLE001
        ok = False
        msg = str(e).strip().splitlines()
        print(f"FAIL {p.name:40s} {msg[-1] if msg else e}")
sys.exit(0 if ok else 1)
