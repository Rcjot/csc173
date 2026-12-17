"""PyTorch Dataset and DataLoaders for paired FiveK preprocessing manifests."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from ..constants import EXPERT_TO_ID, PREFERENCE_COLUMNS


def resolve_path(value: object, project_root: Path) -> Path:
    if value is None or pd.isna(value) or not str(value).strip():
        raise ValueError("Encountered an empty image/mask path.")
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (project_root / path).resolve()


def load_rgb_tiff(path: Path) -> torch.Tensor:
    array = tifffile.imread(path)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"Expected HxWx3 uint16 RGB TIFF: {path}; got {array.shape}")
    if array.dtype != np.uint16:
        raise TypeError(f"Expected uint16 TIFF at {path}; got {array.dtype}")
    array = array.astype(np.float32) / 65535.0
    if not np.isfinite(array).all():
        raise ValueError(f"Non-finite pixel values in {path}")
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def pad_minimum(tensor: torch.Tensor, patch_size: int, is_mask: bool = False) -> torch.Tensor:
    _, height, width = tensor.shape
    ph, pw = max(0, patch_size - height), max(0, patch_size - width)
    if ph or pw:
        if is_mask:
            tensor = F.pad(tensor, (0, pw, 0, ph), mode="constant", value=0)
        else:
            mode = "reflect" if height > 1 and width > 1 and ph < height and pw < width else "replicate"
            tensor = F.pad(tensor, (0, pw, 0, ph), mode=mode)
    return tensor


def crop_triplet(
    input_tensor: torch.Tensor,
    target_tensor: torch.Tensor,
    mask: torch.Tensor,
    patch_size: int,
    random_crop: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if input_tensor.shape != target_tensor.shape:
        raise ValueError("Input and target dimensions do not match.")
    if mask.shape[-2:] != input_tensor.shape[-2:]:
        raise ValueError("Input and mask dimensions do not match.")

    input_tensor = pad_minimum(input_tensor, patch_size)
    target_tensor = pad_minimum(target_tensor, patch_size)
    mask = pad_minimum(mask, patch_size, is_mask=True)
    height, width = input_tensor.shape[-2:]

    if random_crop:
        top = random.randint(0, height - patch_size)
        left = random.randint(0, width - patch_size)
    else:
        top = (height - patch_size) // 2
        left = (width - patch_size) // 2

    region = (..., slice(top, top + patch_size), slice(left, left + patch_size))
    return input_tensor[region], target_tensor[region], mask[region]


class FiveKConditionedDataset(Dataset):
    def __init__(
        self,
        data: pd.DataFrame,
        project_root: Path,
        preference_mean: np.ndarray,
        preference_std: np.ndarray,
        patch_size: int,
        random_crop: bool,
    ) -> None:
        self.data = data.reset_index(drop=True).copy()
        self.project_root = Path(project_root)
        self.preference_mean = np.asarray(preference_mean, dtype=np.float32)
        self.preference_std = np.asarray(preference_std, dtype=np.float32)
        self.patch_size = int(patch_size)
        self.random_crop = bool(random_crop)

    def __len__(self) -> int:
        return len(self.data)

    def _load_mask(self, row: pd.Series, expected_hw: tuple[int, int]) -> np.ndarray:
        mask_saved = str(row["mask_saved"]).strip().lower() in {"true", "1", "yes", "y"}
        mask_value = row.get("valid_mask_path")
        if not mask_saved:
            if pd.notna(mask_value) and str(mask_value).strip():
                raise ValueError(f"{row['sample_id']}: mask_saved is false but a path is populated.")
            return np.ones(expected_hw, dtype=np.uint8)

        path = resolve_path(mask_value, self.project_root)
        if not path.is_file():
            raise FileNotFoundError(f"Missing validity mask for {row['sample_id']}: {path}")
        with Image.open(path) as image:
            mask = (np.asarray(image.convert("L"), dtype=np.uint8) > 0).astype(np.uint8)
        if mask.shape != expected_hw:
            raise ValueError(
                f"Mask/image size mismatch for {row['sample_id']}: {mask.shape} vs {expected_hw}"
            )
        return mask

    def __getitem__(self, index: int) -> dict:
        row = self.data.iloc[index]
        input_tensor = load_rgb_tiff(resolve_path(row["input_rgb_path"], self.project_root))
        target_tensor = load_rgb_tiff(resolve_path(row["target_rgb_path"], self.project_root))
        mask_array = self._load_mask(row, tuple(input_tensor.shape[-2:]))
        mask = torch.from_numpy(mask_array.astype(np.float32)).unsqueeze(0)

        input_tensor, target_tensor, mask = crop_triplet(
            input_tensor, target_tensor, mask, self.patch_size, self.random_crop
        )

        raw_preferences = row[list(PREFERENCE_COLUMNS)].to_numpy(dtype=np.float32)
        preferences = torch.from_numpy((raw_preferences - self.preference_mean) / self.preference_std)
        expert = str(row["expert"]).upper()
        if expert not in EXPERT_TO_ID:
            raise ValueError(f"Unknown expert label {expert!r} in {row['sample_id']}")
        if float(mask.mean()) < 0.50:
            raise RuntimeError(f"Too little valid mask coverage in crop: {row['sample_id']}")

        return {
            "input": input_tensor,
            "target": target_tensor,
            "valid_mask": mask,
            "preferences": preferences,
            "expert_id": torch.tensor(EXPERT_TO_ID[expert], dtype=torch.long),
            "sample_id": str(row["sample_id"]),
            "source_basename": str(row["source_basename"]),
            "expert": expert,
        }


def make_dataloader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    pin_memory: bool = False,
    persistent_workers: bool = False,
) -> DataLoader:
    workers = int(num_workers)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=pin_memory,
        # Worker startup is the dominant per-epoch cost on Windows (spawn); keeping the
        # workers alive avoids paying it once per epoch. Inert without workers.
        persistent_workers=bool(persistent_workers) and workers > 0,
        drop_last=False,
    )
