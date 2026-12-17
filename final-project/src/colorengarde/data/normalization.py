"""Training-derived normalization for the seven FiveK Develop controls."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
from pandas import DataFrame

from ..constants import PREFERENCE_COLUMNS


@dataclass(frozen=True)
class PreferenceNormalization:
    feature_order: tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray
    schema_version: str = "preference-v1"

    def normalize(self, preferences: Mapping[str, float] | Iterable[float] | np.ndarray) -> np.ndarray:
        if isinstance(preferences, Mapping):
            missing = [name for name in self.feature_order if name not in preferences]
            if missing:
                raise ValueError(f"Missing preference values: {missing}")
            values = np.asarray([preferences[name] for name in self.feature_order], dtype=np.float32)
        else:
            values = np.asarray(preferences, dtype=np.float32)
        if values.shape != (len(self.feature_order),):
            raise ValueError(f"Expected {len(self.feature_order)} preferences, got {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError("Preference values must be finite; missing and NaN values are rejected")
        return (values - self.mean) / self.std

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "feature_order": list(self.feature_order),
            "mean": self.mean.astype(float).tolist(),
            "std": self.std.astype(float).tolist(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping) -> "PreferenceNormalization":
        # Artifacts written before this module existed used "preference_order".
        raw_order = payload.get("feature_order") or payload.get("preference_order")
        if not raw_order:
            raise ValueError(
                "Normalization payload must contain feature_order or preference_order"
            )
        feature_order = tuple(raw_order)
        if feature_order != tuple(PREFERENCE_COLUMNS):
            raise ValueError(f"Incompatible preference order: {feature_order}")
        mean = np.asarray(payload["mean"], dtype=np.float32)
        std = np.asarray(payload["std"], dtype=np.float32)
        if mean.shape != (7,) or std.shape != (7,) or not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError("Invalid normalization mean or standard deviation")
        if np.any(std <= 0):
            raise ValueError("Normalization standard deviations must be positive")
        return cls(feature_order, mean, std, str(payload.get("schema_version", "preference-v1")))

    @classmethod
    def fit(cls, frame: DataFrame, feature_order: Iterable[str] = PREFERENCE_COLUMNS) -> "PreferenceNormalization":
        feature_order = tuple(feature_order)
        if feature_order != tuple(PREFERENCE_COLUMNS):
            raise ValueError(f"Feature order must be exactly: {PREFERENCE_COLUMNS}")
        missing = [name for name in feature_order if name not in frame.columns]
        if missing:
            raise ValueError(f"Missing normalization columns: {missing}")
        values = frame[list(feature_order)].to_numpy(dtype=np.float32)
        if values.shape[0] == 0:
            raise ValueError("Cannot fit normalization from an empty training frame")
        if not np.isfinite(values).all():
            raise ValueError("Training normalization data contains missing or non-finite values")
        mean = values.mean(axis=0)
        std = values.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        return cls(feature_order, mean.astype(np.float32), std)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PreferenceNormalization":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

