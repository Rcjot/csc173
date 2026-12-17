import numpy as np
import torch

from colorengarde.constants import PREFERENCE_COLUMNS
from colorengarde.models.package import load_model_package, save_model_package
from colorengarde.models.unet import ConditionedUNet


def test_model_package_round_trip(tmp_path):
    model = ConditionedUNet(base_channels=4)
    path = tmp_path / "model.pt"
    package = {
        "base_channels": 4,
        "patch_size": 256,
        "maximum_image_dimension": 1024,
        "preference_mean": [0.0] * 7,
        "preference_std": [1.0] * 7,
    }
    save_model_package(path, model, package)
    loaded, payload = load_model_package(path, "cpu")
    assert isinstance(loaded, ConditionedUNet)
    assert tuple(payload["preference_feature_order"]) == PREFERENCE_COLUMNS


def test_unet_condition_paths_receive_distinct_experts():
    model = ConditionedUNet(base_channels=4)
    image = torch.rand(1, 3, 16, 16)
    preferences = torch.zeros(1, 7)
    first = model(image, preferences, torch.tensor([0]))
    second = model(image, preferences, torch.tensor([4]))
    assert first.shape == (1, 3, 16, 16)
    assert not torch.allclose(first, second)
