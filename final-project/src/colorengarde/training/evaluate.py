"""Loader evaluation helpers kept separate from training model selection."""

from __future__ import annotations

import torch

from .metrics import batch_metrics, masked_gradient_l1


def evaluate_model(model, loader, device, use_amp: bool = False) -> dict:
    model.eval()
    l1_total = mse_total = weight_total = 0.0
    psnr_total = 0.0
    detail_total = 0.0
    with torch.inference_mode():
        for batch in loader:
            image = batch["input"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            preferences = batch["preferences"].to(device, non_blocking=True)
            expert_ids = batch["expert_id"].to(device, non_blocking=True)
            mask = batch["valid_mask"].to(device, non_blocking=True)
            device_type = device.type if hasattr(device, "type") else str(device).split(":")[0]
            with torch.autocast(device_type=device_type, enabled=use_amp and device_type == "cuda"):
                prediction = model(image, preferences, expert_ids)
            l1, psnr = batch_metrics(prediction, target, mask)
            detail = float(masked_gradient_l1(prediction, target, mask).cpu())
            batch_weight = max(1, len(batch["input"]))
            l1_total += l1 * batch_weight
            psnr_total += psnr * batch_weight
            detail_total += detail * batch_weight
            weight_total += batch_weight
    return {
        "masked_l1": l1_total / max(weight_total, 1.0),
        "psnr": psnr_total / max(weight_total, 1.0),
        "masked_detail_l1": detail_total / max(weight_total, 1.0),
    }
