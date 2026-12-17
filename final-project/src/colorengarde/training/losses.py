"""Training losses for paired FiveK images."""

from __future__ import annotations

import torch

from .metrics import masked_gradient_l1, masked_l1


def masked_l1_loss(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return masked_l1(prediction, target, mask)


def masked_detail_loss(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Gradient-domain L1: penalises missing high-frequency structure, not just tone."""
    return masked_gradient_l1(prediction, target, mask)


def combined_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    detail_weight: float = 0.0,
) -> torch.Tensor:
    """``masked_l1 + detail_weight * masked_detail_loss``.

    ``detail_weight=0`` reproduces the original pure-L1 objective exactly, so existing
    runs stay comparable.
    """

    base = masked_l1(prediction, target, mask)
    weight = float(detail_weight)
    if weight <= 0.0:
        return base
    return base + weight * masked_detail_loss(prediction, target, mask)
