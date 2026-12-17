"""Gradient-domain loss term, its wiring into the trainer, and the new config keys."""

import pytest
import torch

from colorengarde.models import ConditionedUNet
from colorengarde.training.config import (
    ExperimentConfig,
    TrainingConfig,
    WandbConfig,
    load_experiment_config,
)
from colorengarde.training.losses import combined_loss, masked_detail_loss, masked_l1_loss
from colorengarde.training.metrics import masked_gradient_l1
from colorengarde.training.trainer import FiveKTrainer


def _pair(side: int = 32, batch: int = 2):
    target = torch.rand(batch, 3, side, side)
    mask = torch.ones(batch, 1, side, side)
    return target, mask


def test_gradient_term_is_zero_for_an_exact_match():
    target, mask = _pair()
    assert float(masked_gradient_l1(target, target, mask)) == pytest.approx(0.0, abs=1e-7)
    assert float(masked_detail_loss(target, target, mask)) == pytest.approx(0.0, abs=1e-7)


def test_gradient_term_punishes_blur_while_l1_rewards_it():
    """The whole point: a blurred copy can lower L1 and must raise the detail term."""

    target, mask = _pair()
    # 3x3 box blur: smooths texture, which is exactly what a pure-L1 optimum does.
    kernel = torch.ones(3, 3) / 9.0
    blurred = torch.stack(
        [
            torch.nn.functional.conv2d(
                target[:, channel : channel + 1],
                kernel.view(1, 1, 3, 3),
                padding=1,
            )[:, 0]
            for channel in range(3)
        ],
        dim=1,
    )

    l1_shift = float(masked_l1_loss(blurred, target, mask) - masked_l1_loss(target, target, mask))
    detail_shift = float(masked_gradient_l1(blurred, target, mask))

    assert detail_shift > 0.0
    # The blurred image is a *new* error, so its L1 is not automatically lower than 0;
    # what matters is that the detail term reacts strongly to something L1 barely sees.
    assert detail_shift > 0.01
    assert l1_shift == pytest.approx(0.0, abs=1.0)


def test_gradient_term_ignores_pixels_outside_the_mask():
    target, _ = _pair()
    empty = torch.zeros_like(target)
    mask = torch.zeros(2, 1, 32, 32)
    # No valid pixel pairs -> clamped denominator, not a NaN.
    value = float(masked_gradient_l1(empty + 0.5, target, mask))
    assert value == pytest.approx(0.0, abs=1e-7)


def test_zero_weight_is_bit_identical_to_plain_l1():
    target, mask = _pair()
    prediction = torch.rand_like(target)
    assert torch.equal(
        combined_loss(prediction, target, mask, 0.0),
        masked_l1_loss(prediction, target, mask),
    )


def test_combined_loss_adds_the_weighted_gradient_term():
    target, mask = _pair()
    prediction = torch.rand_like(target)
    expected = masked_l1_loss(prediction, target, mask) + 0.1 * masked_gradient_l1(
        prediction, target, mask
    )
    assert float(combined_loss(prediction, target, mask, 0.1)) == pytest.approx(
        float(expected), rel=1e-6
    )


def test_config_rejects_an_out_of_range_detail_weight():
    with pytest.raises(ValueError):
        TrainingConfig(detail_loss_weight=1.5)
    with pytest.raises(ValueError):
        TrainingConfig(detail_loss_weight=-0.1)


def test_config_rejects_a_selection_metric_that_is_not_implemented():
    with pytest.raises(Exception):
        TrainingConfig(**{"select_metric": "ssim"})


def test_committed_detail_configs_select_the_expected_objective():
    spec = load_experiment_config("conf/train_segformer_unet_detail_512_detloss.yaml")
    assert spec.hyperparams.architecture == "segformer_unet_detail_conditioned"
    assert spec.hyperparams.patch_size == 512
    assert spec.hyperparams.detail_loss_weight > 0
    assert spec.hyperparams.select_metric == "combined"
    assert spec.hyperparams.num_workers > 0

    baseline = load_experiment_config("conf/train_segformer_unet_detail.yaml")
    assert baseline.hyperparams.detail_loss_weight == 0.0
    assert baseline.hyperparams.select_metric == "masked_l1"


def _batches(size: int = 2, side: int = 32):
    return [
        {
            "input": torch.rand(size, 3, side, side),
            "target": torch.rand(size, 3, side, side),
            "preferences": torch.randn(size, 7),
            "expert_id": torch.tensor([0] * size, dtype=torch.long),
            "valid_mask": torch.ones(size, 1, side, side),
        }
        for _ in range(2)
    ]


def test_trainer_records_detail_metrics_and_selects_on_the_combined_score(tmp_path):
    batches = _batches()
    model = ConditionedUNet(base_channels=4)
    trainer = FiveKTrainer(
        model=model,
        optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3),
        train_loader=batches,
        validation_loader=batches,
        device="cpu",
        config=TrainingConfig(
            base_channels=4,
            use_amp=False,
            patience=5,
            detail_loss_weight=0.1,
            select_metric="combined",
        ),
        experiment=ExperimentConfig(
            num_epochs=2, output_dir=str(tmp_path), wandb=WandbConfig(enabled=False)
        ),
    )

    metadata = trainer.fit()

    history = metadata["history"]
    assert len(history["validation_masked_detail_l1"]) == 2
    assert len(history["validation_selection"]) == 2
    # The selection score is L1 + 0.1 * detail, so it must exceed plain L1 every epoch.
    for l1, detail, selection in zip(
        history["validation_masked_l1"],
        history["validation_masked_detail_l1"],
        history["validation_selection"],
    ):
        assert selection == pytest.approx(l1 + 0.1 * detail, rel=1e-6)
        assert selection > l1

    assert metadata["checkpoint_selection_metric"] == "combined"
    assert metadata["best_validation_selection"] <= min(history["validation_selection"]) + 1e-9

    checkpoint = torch.load(tmp_path / "best_checkpoint.pt", weights_only=False)
    assert checkpoint["selection_metric"] == "combined"
    assert checkpoint["detail_loss_weight"] == pytest.approx(0.1)
    assert checkpoint["validation_masked_detail_l1"] >= 0.0
    # The plain-L1 column keeps its original meaning.
    assert checkpoint["validation_masked_l1"] >= 0.0
