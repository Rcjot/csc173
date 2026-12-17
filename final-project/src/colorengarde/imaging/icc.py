"""High-precision embedded-ICC TIFF conversion helpers."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import tifffile
from PIL import ImageCms


def read_rgb16_tiff(path: str | Path) -> tuple[np.ndarray, bytes]:
    path = Path(path)
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        if page.photometric.name.lower() != "rgb":
            raise ValueError(f"Expected RGB TIFF photometric data, got {page.photometric}")
        array = page.asarray()
        tag = page.tags.get(34675)
        if tag is None:
            raise ValueError(f"No embedded ICC profile in {path}")
        profile = tag.value
        if not isinstance(profile, bytes):
            profile = bytes(profile)
    if array.dtype != np.uint16 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"Expected uint16 HxWx3 TIFF, got {array.dtype} {array.shape}")
    return array, profile


def profile_description(profile_bytes: bytes) -> str:
    profile = ImageCms.ImageCmsProfile(io.BytesIO(profile_bytes))
    return ImageCms.getProfileDescription(profile).strip()


def sRGB_profile_bytes() -> bytes:
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
