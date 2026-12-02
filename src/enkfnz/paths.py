"""
Locate the repository root, so notebooks and scripts can find results/ and tests/data/.

Notebooks have no __file__, and Jupyter may start in notebooks/ or in the
repository root. repo_root() walks up from the current working directory
until it finds pyproject.toml.
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["repo_root", "figures_dir", "tables_dir"]


def repo_root(start: str | Path | None = None) -> Path:
    """Return the folder that contains pyproject.toml (the repository root)."""
    p = Path(start or Path.cwd()).resolve()
    for d in (p, *p.parents):
        if (d / "pyproject.toml").exists() and (d / "src" / "enkfnz").exists():
            return d
    raise FileNotFoundError("Could not find the enkf-streamflow-nz repository root "
                            "(looked for pyproject.toml above the current folder).")


def figures_dir() -> Path:
    d = repo_root() / "results" / "figures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def tables_dir() -> Path:
    d = repo_root() / "results" / "tables"
    d.mkdir(parents=True, exist_ok=True)
    return d
