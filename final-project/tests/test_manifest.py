import numpy as np
import pandas as pd
import pytest

from colorengarde.constants import PREFERENCE_COLUMNS
from colorengarde.data.manifest import validate_manifest


def test_manifest_rejects_missing_preference_columns():
    frame = pd.DataFrame({"sample_id": ["1"]})
    with pytest.raises(ValueError, match="Manifest missing"):
        validate_manifest(frame)


def test_manifest_preserves_rows_when_eligibility_is_not_required():
    row = {
        "sample_id": "1",
        "source_basename": "a",
        "expert": "A",
        "split": "debug",
        "input_rgb_path": "input.tif",
        "target_rgb_path": "target.tif",
    }
    row.update({column: np.nan for column in PREFERENCE_COLUMNS})
    validated = validate_manifest(pd.DataFrame([row]))
    assert len(validated) == 1


def test_manifest_filters_only_eligible_rows():
    row = {
        "sample_id": "1", "source_basename": "a", "expert": "A", "split": "debug",
        "input_rgb_path": "input.tif", "target_rgb_path": "target.tif",
    }
    row.update({column: 1.0 for column in PREFERENCE_COLUMNS})
    validated = validate_manifest(pd.DataFrame([row]), require_eligible=True)
    assert len(validated) == 1
