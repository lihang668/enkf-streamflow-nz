# Make `import enkfnz` work when running pytest from the repo root without
# installing the package (pip install -e . also works and is preferred).
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
