"""Compatibility helpers for the inference checkpoint package."""

from __future__ import annotations

from pathlib import Path

from ..models.package import load_model_package


def load_checkpoint(path: str | Path, device="cpu"):
    return load_model_package(path, device)
