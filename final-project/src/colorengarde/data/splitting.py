"""Source-grouped train, validation, and test split utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def validate_source_split(frame: pd.DataFrame, split_column: str = "split") -> None:
    if "source_basename" not in frame or split_column not in frame:
        raise ValueError("Split validation requires source_basename and split columns")
    groups = frame.groupby("source_basename", sort=False)[split_column].nunique(dropna=False)
    leaked = groups[groups > 1]
    if not leaked.empty:
        raise ValueError(f"Source-image leakage across splits: {leaked.index.tolist()[:20]}")


def source_grouped_split(
    frame: pd.DataFrame,
    train: pd.DataFrame | None = None,
    split_column: str = "split",
) -> pd.DataFrame:
    """Apply utility-split identifiers to a manifest by source basename."""
    if train is not None:
        raise ValueError("Use utility split JSON metadata or create a single split frame")
    if split_column not in frame:
        raise ValueError(f"Missing split column: {split_column}")
    result = frame.copy()
    validate_source_split(result, split_column)
    return result


def save_split_manifest(frame: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    validate_source_split(frame)
    frame.to_csv(path, index=False)
