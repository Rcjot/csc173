"""Manifest loading and validation for FiveK conditioning records."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..constants import EXPERT_TO_ID, PREFERENCE_COLUMNS
from .splitting import validate_source_split


REQUIRED_COLUMNS = {
    "sample_id", "source_basename", "expert", "split",
    "input_rgb_path", "target_rgb_path",
    *PREFERENCE_COLUMNS,
}


def load_manifest(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    validate_manifest(frame)
    return frame


def validate_manifest(frame: pd.DataFrame, require_eligible: bool = False) -> pd.DataFrame:
    missing = sorted(REQUIRED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(f"Manifest missing required columns: {missing}")
    if frame["sample_id"].isna().any() or frame["sample_id"].astype(str).duplicated().any():
        raise ValueError("sample_id values must be present and unique")
    bad_experts = sorted(set(frame["expert"].dropna().astype(str).str.upper()) - set(EXPERT_TO_ID))
    if bad_experts:
        raise ValueError(f"Invalid expert labels: {bad_experts}")

    values = frame[list(PREFERENCE_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    frame = frame.copy()
    frame[list(PREFERENCE_COLUMNS)] = values
    frame["expert"] = frame["expert"].astype(str).str.upper()

    if require_eligible:
        eligibility = frame[list(PREFERENCE_COLUMNS)].notna().all(axis=1)
        eligibility &= frame[list(PREFERENCE_COLUMNS)].map(np.isfinite).all(axis=1)
        frame = frame.loc[eligibility].copy()
        if frame.empty:
            raise ValueError("No conditioned-training records remain eligible")
    return frame


def merge_source_metadata(frame: pd.DataFrame, source: pd.DataFrame) -> pd.DataFrame:
    if "source_basename" not in source:
        raise ValueError("Source metadata requires source_basename")
    overlap = set(frame.columns).intersection(set(source.columns)) - {"source_basename"}
    if overlap:
        raise ValueError(f"Manifest/source metadata has ambiguous columns: {sorted(overlap)}")
    return frame.merge(source, on="source_basename", how="left", validate="many_to_one")


def load_training_frame(
    processed_path: str | Path,
    metadata_path: str | Path,
    splits_path: str | Path,
    *,
    require_eligible: bool = True,
) -> pd.DataFrame:
    """Join the three manifests into one train/validation/test-ready frame.

    Reproduces the Notebook 03 -> 04 -> 05 join in one place so every driver (notebook or
    script) selects *identical* records: the per-rendition preferences and eligibility
    flags come from the source metadata manifest, the image paths and preprocessing
    status from the processed manifest, and the source-grouped split from the split
    file. Sourcing preference values from the wrong file would silently change labels.
    """

    for path in (processed_path, metadata_path, splits_path):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Required manifest not found: {path}")

    processed = pd.read_csv(processed_path, low_memory=False)
    metadata = pd.read_csv(metadata_path, low_memory=False)
    splits = pd.read_csv(splits_path, low_memory=False)

    for label, frame, required in (
        (
            "processed manifest",
            processed,
            {
                "sample_id", "source_basename", "expert", "preprocessing_status",
                "input_rgb_path", "target_rgb_path", "valid_mask_path", "mask_saved",
            },
        ),
        (
            "source metadata manifest",
            metadata,
            {"sample_id", "source_basename", "expert", "conditioned_training_eligible",
             *PREFERENCE_COLUMNS},
        ),
        ("group split", splits, {"sample_id", "source_basename", "expert", "split"}),
    ):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{label} missing columns: {sorted(missing)}")
        if frame["sample_id"].duplicated().any():
            raise ValueError(f"{label} contains duplicate sample_id values")

    metadata = metadata.copy()
    metadata["expert"] = metadata["expert"].astype(str).str.strip().str.upper()
    if not set(metadata["expert"]).issubset(set(EXPERT_TO_ID)):
        bad = sorted(set(metadata["expert"]) - set(EXPERT_TO_ID))
        raise ValueError(f"Unrecognized expert labels in source metadata: {bad}")
    for column in PREFERENCE_COLUMNS:
        metadata[column] = pd.to_numeric(metadata[column], errors="coerce")

    # Preferences and eligibility are authoritative in the source metadata manifest;
    # drop the processed manifest's copies so the merge cannot mislabel a column.
    metadata_only = ["conditioned_training_eligible", *PREFERENCE_COLUMNS]
    frame = processed.drop(columns=[c for c in metadata_only if c in processed.columns]).merge(
        metadata[
            ["sample_id", "source_basename", "expert", "conditioned_training_eligible",
             *PREFERENCE_COLUMNS]
        ],
        on="sample_id",
        how="left",
        suffixes=("_processed", "_metadata"),
        validate="one_to_one",
        indicator=True,
    )
    if not frame["_merge"].eq("both").all():
        missing_ids = frame.loc[frame["_merge"] != "both", "sample_id"].head(10).tolist()
        raise ValueError(f"Processed samples missing source metadata: {missing_ids}")

    for column in ("source_basename", "expert"):
        left = frame[f"{column}_processed"].astype(str).str.strip().str.casefold()
        right = frame[f"{column}_metadata"].astype(str).str.strip().str.casefold()
        if not left.eq(right).all():
            bad_ids = frame.loc[~left.eq(right), "sample_id"].head(10).tolist()
            raise ValueError(f"{column} mismatch between processed and metadata rows: {bad_ids}")

    frame["source_basename"] = frame["source_basename_metadata"]
    frame["expert"] = frame["expert_metadata"]
    frame = frame.drop(
        columns=[
            "_merge",
            "source_basename_processed",
            "source_basename_metadata",
            "expert_processed",
            "expert_metadata",
        ]
    )

    if require_eligible:
        eligible = (
            frame["preprocessing_status"].astype(str).eq("OK")
            & _as_bool_series(frame["conditioned_training_eligible"])
            & frame[list(PREFERENCE_COLUMNS)].notna().all(axis=1)
            & frame["expert"].isin(EXPERT_TO_ID)
        )
        frame = frame.loc[eligible].copy()

    frame = frame.merge(
        splits[["sample_id", "source_basename", "expert", "split"]],
        on=["sample_id", "source_basename", "expert"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if not frame["_merge"].eq("both").all():
        missing_ids = frame.loc[frame["_merge"] != "both", "sample_id"].head(10).tolist()
        raise ValueError(f"Eligible processed rows absent from the source-group split: {missing_ids}")
    frame = frame.drop(columns="_merge")

    allowed = {"train", "validation", "test"}
    unexpected = sorted(set(frame["split"].dropna().unique()) - allowed)
    if unexpected:
        raise ValueError(f"Unexpected split labels: {unexpected}")

    frame = validate_manifest(frame, require_eligible=require_eligible)
    validate_source_split(frame)
    return frame.reset_index(drop=True)


def _as_bool_series(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


