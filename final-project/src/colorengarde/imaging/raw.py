"""Deterministic rawpy rendering with an explicit documented contract."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rawpy


@dataclass(frozen=True)
class RawRenderConfig:
    use_camera_wb: bool = True
    use_auto_wb: bool = False
    no_auto_bright: bool = True
    output_color: int = 1
    output_bps: int = 16
    gamma: tuple[float, float] = (1.0, 1.0)
    demosaic_algorithm: int = 1
    user_flip: int = 0

    def to_dict(self) -> dict:
        return {
            "use_camera_wb": self.use_camera_wb,
            "use_auto_wb": self.use_auto_wb,
            "no_auto_bright": self.no_auto_bright,
            "output_color": int(self.output_color),
            "output_bps": self.output_bps,
            "gamma": list(self.gamma),
            "demosaic_algorithm": int(self.demosaic_algorithm),
            "user_flip": self.user_flip,
        }


def render_dng(path: str | Path, config: RawRenderConfig | None = None) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    config = config or RawRenderConfig()
    with rawpy.imread(str(path)) as raw:
        linear = raw.postprocess(
            use_camera_wb=config.use_camera_wb,
            use_auto_wb=config.use_auto_wb,
            no_auto_bright=config.no_auto_bright,
            output_color=config.output_color,
            output_bps=config.output_bps,
            gamma=config.gamma,
            demosaic_algorithm=rawpy.DemosaicAlgorithm(config.demosaic_algorithm),
            user_flip=config.user_flip,
        )
    if linear.dtype != np.uint16:
        raise TypeError(f"Expected rawpy uint16 output, got {linear.dtype}")
    if linear.ndim != 3 or linear.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RAW render, got {linear.shape}")

    # Apply the standard sRGB transfer function to linear-light sRGB-primary values.
    x = linear.astype(np.float32) / 65535.0
    encoded = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)
    return np.clip(np.rint(encoded * 65535.0), 0, 65535).astype(np.uint16)
