import numpy as np
import pytest
import torch

from colorengarde.constants import PREFERENCE_COLUMNS
from colorengarde.inference.predictor import ColorGrader
from colorengarde.models import (
    ConditionedUNet,
    ExpertConditionedUNet,
    ImageOnlyUNet,
)
from colorengarde.models.package import load_model_package, save_model_package
from colorengarde.models.registry import conditioning_inputs, get_model_class, run_model
from colorengarde.training import FiveKTrainer
from colorengarde.training.config import ExperimentConfig, TrainingConfig, WandbConfig


def test_expert_only_unet_contract():
    model = ExpertConditionedUNet(base_channels=8)
    image = torch.rand(2, 3, 64, 64)
    expert_ids = torch.tensor([0, 4], dtype=torch.long)

    output = model(image, expert_ids)

    assert output.shape == (2, 3, 64, 64)
    assert conditioning_inputs(model) == ("image", "expert_ids")
    assert get_model_class("expert_conditioned_unet") is ExpertConditionedUNet


def test_expert_only_unet_rejects_the_conditioned_signature():
    model = ExpertConditionedUNet(base_channels=8)
    image = torch.rand(1, 3, 16, 16)
    with pytest.raises(TypeError):
        model(image, torch.zeros(1, 7), torch.tensor([0]))


def test_expert_only_unet_has_no_preference_or_film_path():
    model = ExpertConditionedUNet(base_channels=8)
    names = dict(model.named_modules())

    assert "preference_encoder" not in names
    assert not [name for name in names if name.startswith("film")]
    assert not [name for name in names if "condition_projection" in name]


def test_expert_only_starts_identical_to_plain_unet_and_learns_to_differ():
    torch.manual_seed(0)
    plain = ImageOnlyUNet(base_channels=8)
    expert = ExpertConditionedUNet(base_channels=8)
    # Same weights for the shared trunk so the comparison isolates the expert path.
    expert.load_state_dict({**expert.state_dict(), **plain.state_dict()}, strict=False)

    image = torch.rand(2, 3, 32, 32)
    expert_ids = torch.tensor([0, 4], dtype=torch.long)
    targets = torch.rand(2, 3, 32, 32)

    with torch.inference_mode():
        before = expert(image, expert_ids)
        # Gain is 1 and bias is 0 at init: the model *is* the plain U-Net.
        assert torch.allclose(before, plain(image), atol=1e-6)

    # Train only the conditioning path so the test measures exactly that path.
    expert_params = [
        *expert.expert_embedding.parameters(),
        *expert.expert_gain.parameters(),
        *expert.expert_bias.parameters(),
    ]
    optimizer = torch.optim.Adam(expert_params, lr=0.05)
    for _ in range(25):
        optimizer.zero_grad()
        loss = torch.nn.functional.l1_loss(expert(image, expert_ids), targets)
        loss.backward()
        optimizer.step()

    with torch.inference_mode():
        single = image[:1]
        out_a = expert(single, torch.tensor([0]))
        out_e = expert(single, torch.tensor([4]))
        gain_0, _ = expert.expert_transform(torch.tensor([0]))
        gain_4, _ = expert.expert_transform(torch.tensor([4]))

    assert not torch.allclose(gain_0, gain_4), "the embedding never differentiated the experts"
    assert not torch.allclose(out_a, out_e), "the expert path never influenced the output"
    assert (out_a - out_e).abs().max() > 1e-4


def test_parameter_count_is_close_to_the_plain_unet():
    plain = sum(p.numel() for p in ImageOnlyUNet(base_channels=16).parameters())
    expert = sum(p.numel() for p in ExpertConditionedUNet(base_channels=16).parameters())
    film = sum(p.numel() for p in ConditionedUNet(base_channels=16).parameters())

    # 5x32 embedding + two 32->3 heads = 358 parameters on top of the plain U-Net.
    assert expert == 1_942_969
    assert expert > plain
    assert (expert - plain) / plain < 0.01  # +0.018% capacity, not a new backbone
    assert expert < film


def test_run_model_dispatches_all_three_shapes():
    image = torch.rand(2, 3, 32, 32)
    preferences = torch.randn(2, 7)
    expert_ids = torch.tensor([1, 3], dtype=torch.long)

    plain = ImageOnlyUNet(base_channels=8)
    expert = ExpertConditionedUNet(base_channels=8)
    film = ConditionedUNet(base_channels=8)

    assert run_model(plain, image).shape == (2, 3, 32, 32)
    assert run_model(expert, image, None, expert_ids).shape == (2, 3, 32, 32)
    assert run_model(expert, image, preferences, expert_ids).shape == (2, 3, 32, 32)
    assert run_model(film, image, preferences, expert_ids).shape == (2, 3, 32, 32)

    with pytest.raises(ValueError, match="preferences"):
        run_model(film, image, None, expert_ids)
    with pytest.raises(ValueError, match="expert"):
        run_model(expert, image, preferences, None)
    with pytest.raises(ValueError, match="expert"):
        run_model(expert, image)  # expert id is required, none supplied


def test_expert_only_package_round_trip_and_inference(tmp_path):
    path = tmp_path / "expert_only.pt"
    save_model_package(
        path,
        ExpertConditionedUNet(base_channels=4),
        {
            "architecture_name": "expert_conditioned_unet",
            "base_channels": 4,
            "expert_count": 5,
            "expert_embedding_dim": 32,
            "preference_mean": [0.0] * 7,
            "preference_std": [1.0] * 7,
        },
    )

    model, payload = load_model_package(path, "cpu")
    assert isinstance(model, ExpertConditionedUNet)
    assert payload["architecture_name"] == "expert_conditioned_unet"

    grader = ColorGrader(path, device="cpu")
    assert grader.uses_expert is True
    assert grader.uses_preferences is False

    image = np.full((16, 16, 3), 120, dtype=np.uint8)
    # No preferences supplied: an (X, E) checkpoint must not demand them.
    rgb = grader.predict(image, expert="C")
    assert rgb.shape == (16, 16, 3)
    assert grader.last_metadata["expert"] == "C"
    assert grader.last_metadata["preferences"] is None
    assert grader.last_metadata["conditioning_inputs"] == ["image", "expert_ids"]


def test_trainer_trains_the_expert_only_model(tmp_path):
    model = ExpertConditionedUNet(base_channels=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    def batch(size=2, side=32):
        return {
            "input": torch.rand(size, 3, side, side),
            "target": torch.rand(size, 3, side, side),
            "preferences": torch.randn(size, 7),
            "expert_id": torch.tensor([0, 4], dtype=torch.long)[:size],
            "valid_mask": torch.ones(size, 1, side, side, dtype=torch.bool),
        }

    trainer = FiveKTrainer(
        model=model,
        optimizer=optimizer,
        train_loader=[batch(), batch()],
        validation_loader=[batch()],
        device="cpu",
        config=TrainingConfig(
            architecture="expert_conditioned_unet",
            base_channels=4,
            use_amp=False,
            patience=5,
        ),
        experiment=ExperimentConfig(
            num_epochs=2,
            output_dir=str(tmp_path),
            wandb=WandbConfig(enabled=False),
        ),
    )

    metadata = trainer.fit()

    assert len(metadata["history"]["validation_masked_l1"]) == 2
    checkpoint = torch.load(tmp_path / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    assert checkpoint["architecture_name"] == "expert_conditioned_unet"
    assert checkpoint["preference_feature_order"] == list(PREFERENCE_COLUMNS)
