"""Reproducible paired FiveK preprocessing orchestration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from PIL import Image

from .raw import RawRenderConfig, render_dng


class FiveKPreprocessor:
    def __init__(self, output_root: str | Path, raw_config: RawRenderConfig | None = None):
        self.output_root = Path(output_root)
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.raw_config = raw_config or RawRenderConfig()

    def render_source(self, dng_path: str | Path, basename: str) -> tuple[Path, np.ndarray]:
        output_dir = self.output_root / "inputs"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{basename}.tif"
        array = render_dng(dng_path, self.raw_config)
        tifffile.imwrite(output_path, array, photometric="rgb")
        return output_path, array

    def save_mask(self, basename: str, expert: str, mask: np.ndarray) -> Path:
        output_dir = self.output_root / "masks"
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"{basename}_{expert.upper()}.png"
        Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(path)
        return path

    def preprocess(self, manifest: pd.DataFrame) -> pd.DataFrame:
        audit = manifest.copy()
        audit["preprocessing_status"] = "not_implemented"
        audit["preprocessing_version"] = "fivek-preprocessing-v1"
        return audit
