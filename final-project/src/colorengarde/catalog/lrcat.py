"""Read-only SQLite access to the Lightroom catalog."""

from __future__ import annotations

import sqlite3
from pathlib import Path


def open_lrcat_readonly(path: str | Path) -> sqlite3.Connection:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    connection = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection
