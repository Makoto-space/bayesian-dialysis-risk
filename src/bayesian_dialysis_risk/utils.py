from __future__ import annotations

from pathlib import Path
from collections.abc import Sequence


def find_project_root(
    markers: Sequence[str] = ("data/raw", "notebooks", "pyproject.toml"),
    start: str | Path | None = None,
) -> Path:
    """Find the project root by searching upward for required marker paths."""
    current = Path(start).resolve() if start is not None else Path.cwd().resolve()

    for candidate in [current, *current.parents]:
        if all((candidate / marker).exists() for marker in markers):
            return candidate

    return current


def format_repo_path(path: str | Path, root: str | Path | None = None) -> str:
    """Return a repository-relative path when possible."""
    path = Path(path).resolve()

    if root is None:
        root = find_project_root()
    root = Path(root).resolve()

    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)     
   
