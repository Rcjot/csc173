"""RGB/PIL preprocessing for deployed inference."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image


def preprocess_rgb(image, max_dimension: int = 1024) -> tuple[torch.Tensor, tuple[int, int]]:
    if isinstance(image, Image.Image):
        array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    else:
        array = np.asarray(image)
        if array.dtype != np.uint8:
            raise TypeError(f"Rendered RGB inference arrays must be uint8, got {array.dtype}")
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB array, got {array.shape}")
    height, width = array.shape[:2]
    longest = max(height, width)
    if max_dimension > 0 and longest > max_dimension:
        scale = max_dimension / longest
        width = max(1, round(width * scale))
        height = max(1, round(height * scale))
        array = np.asarray(Image.fromarray(array, mode="RGB").resize((width, height), Image.Resampling.LANCZOS))

    # Pooling/upsampling in the U-Net uses 16-pixel stages. Pad externally divisible
    # dimensions to avoid shape mismatches in deployment.
    height, width = array.shape[:2]
    padded_height = max(16, ((height + 15) // 16) * 16)
    padded_width = max(16, ((width + 15) // 16) * 16)
    if (padded_height, padded_width) != (height, width):
        canvas = np.zeros((padded_height, padded_width, 3), dtype=np.uint8)
        canvas[:height, :width] = array
        array = canvas

    tensor = torch.from_numpy(array.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    return tensor.contiguous(), (height, width)
