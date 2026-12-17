"""Checkpoint compatibility helpers."""

from __future__ import annotations

from pathlib import Path

import torch


def torch_load(path: str | Path, device: str | torch.device = "cpu") -> dict:
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint payload must be a dictionary")
    return payload
