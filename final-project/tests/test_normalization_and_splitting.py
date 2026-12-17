import numpy as np
import pandas as pd
import pytest

from colorengarde.constants import PREFERENCE_COLUMNS
from colorengarde.data.normalization import PreferenceNormalization
from colorengarde.data.splitting import validate_source_split


def test_preference_normalization_fit_normalize_and_round_trip(tmp_path):
    frame = pd.DataFrame({column: [0.0, 2.0] for column in PREFERENCE_COLUMNS})
    normalization = PreferenceNormalization.fit(frame)
    normalized = normalization.normalize({column: 1.0 for column in PREFERENCE_COLUMNS})
    assert normalized.shape == (7,)
    assert np.isfinite(normalized).all()
    path = tmp_path / "normalization.json"
    normalization.save(path)
    assert PreferenceNormalization.load(path).feature_order == PREFERENCE_COLUMNS


def test_normalization_rejects_missing_nan_and_wrong_length():
    normalization = PreferenceNormalization(
        PREFERENCE_COLUMNS,
        np.zeros(7, dtype=np.float32),
        np.ones(7, dtype=np.float32),
    )
    with pytest.raises(ValueError):
        normalization.normalize([1.0] * 6)
    with pytest.raises(ValueError):
        normalization.normalize([np.nan] * 7)


def test_source_split_rejects_leakage():
    frame = pd.DataFrame({"source_basename": ["a", "a", "b"], "split": ["train", "test", "train"]})
    with pytest.raises(ValueError, match="leakage"):
        validate_source_split(frame)


def test_normalization_from_dict_accepts_legacy_preference_order_key():
    payload = {
        "schema_version": "preference_normalization_v1",
        "preference_order": list(PREFERENCE_COLUMNS),
        "mean": [0.0] * 7,
        "std": [1.0] * 7,
    }
    normalization = PreferenceNormalization.from_dict(payload)
    assert normalization.feature_order == PREFERENCE_COLUMNS
    assert normalization.normalize([0.0] * 7).tolist() == [0.0] * 7
