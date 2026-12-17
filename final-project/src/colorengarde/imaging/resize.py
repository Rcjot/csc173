"""Aspect-preserving uint16 RGB resizing."""

from __future__ import annotations

import cv2
import numpy as np


def resize_rgb16(image: np.ndarray, max_dimension: int) -> np.ndarray:
    """Resize a uint16 HxWx3 RGB image without changing aspect ratio."""
    if max_dimension == 0:
        return image
    if image.dtype != np.uint16 or image.ndim != 3 or image.shape[2] != 3:
        raise TypeError(f"Expected uint16 HxWx3 RGB, got {image.dtype} {image.shape}")

    height, width = image.shape[:2]
    longest_side = max(height, width)
    if longest_side <= max_dimension:
        return image

    scale = max_dimension / longest_side
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    return cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA,
    )
