import torch

from colorengarde.models import ConditionedUNet


def test_conditioned_unet_contract():
    model = ConditionedUNet(base_channels=8)
    image = torch.rand(2, 3, 256, 256)
    preferences = torch.rand(2, 7)
    expert_ids = torch.tensor([0, 4], dtype=torch.long)
    output = model(image, preferences, expert_ids)
    assert output.shape == (2, 3, 256, 256)
