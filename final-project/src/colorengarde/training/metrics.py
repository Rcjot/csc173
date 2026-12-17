"""Masked image reconstruction metrics."""

import torch


def masked_l1(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.expand_as(prediction)
    return ((prediction - target).abs() * mask).sum() / mask.sum().clamp_min(1.0)


def masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.expand_as(prediction)
    return (((prediction - target) ** 2) * mask).sum() / mask.sum().clamp_min(1.0)


def masked_gradient_l1(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Mean absolute difference between image gradients inside the validity mask.

    Per-pixel L1 has a locally smooth optimum, so a loss made only of ``masked_l1``
    rewards blur: the M7 SegFormer run kept ~51% of the target's high-frequency energy
    while still beating the conv U-Net on masked L1. Comparing first differences
    instead of intensities makes lost detail directly expensive.

    Only pixel pairs where *both* neighbours are valid contribute, so mask borders do
    not inject a spurious gradient and a black padded region cannot dominate.
    """

    valid = mask.expand_as(prediction)
    total = prediction.new_zeros(())
    weight = prediction.new_zeros(())
    for axis in (-2, -1):
        size = prediction.shape[axis]
        if size < 2:  # a 1-pixel axis has no gradient; skip rather than divide by zero
            continue
        pred_delta = prediction.narrow(axis, 1, size - 1) - prediction.narrow(axis, 0, size - 1)
        target_delta = target.narrow(axis, 1, size - 1) - target.narrow(axis, 0, size - 1)
        pair = valid.narrow(axis, 1, size - 1) * valid.narrow(axis, 0, size - 1)
        total = total + ((pred_delta - target_delta).abs() * pair).sum()
        weight = weight + pair.sum()
    return total / weight.clamp_min(1.0)



def batch_metrics(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> tuple[float, float]:
    mse = masked_mse(prediction, target, mask)
    psnr = 10.0 * torch.log10(1.0 / mse.clamp_min(1e-10))
    return float(masked_l1(prediction, target, mask).detach().cpu()), float(psnr.detach().cpu())
