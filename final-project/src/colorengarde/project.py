"""Project-root discovery and runtime path helpers."""

from __future__ import annotations

import sys
from pathlib import Path


def find_project_root(start: str | Path | None = None) -> Path:
    start = Path(start or Path.cwd()).resolve()
    for candidate in (start, *start.parents):
        if (candidate / "AGENTS.md").exists() and (candidate / "pyproject.toml").exists():
            return candidate
    return start


def setup_project(project_root: str | Path | None = None) -> dict:
    root = find_project_root(project_root)
    src_dir = root / "src"
    if str(src_dir) not in sys.path:
        sys.path.append(str(src_dir))
    return {"root": root, "src": src_dir}
