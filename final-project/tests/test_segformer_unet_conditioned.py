"""M7: SegFormer-B0 encoder with a FiLM-conditioned convolutional decoder."""

import numpy as np
import pytest
import torch

from colorengarde.constants import PREFERENCE_COLUMNS
from colorengarde.models import (
    ConditionedUNet,
    ExpertSemanticConditionedUNet,
    SegformerUNetConditioned,
    SemanticConditionedUNet,
)
from colorengarde.models.package import load_model_package, save_model_package
from colorengarde.models.registry import conditioning_inputs, get_model_class, run_model
from colorengarde.training import FiveKTrainer
from colorengarde.training.config import ExperimentConfig, TrainingConfig, WandbConfig

SEGFORMER = "nvidia/segformer-b0-finetuned-ade-512-512"


def _m7(**kwargs) -> SegformerUNetConditioned:
    """Build M7, skipping the test when the pretrained encoder is unavailable."""

    kwargs.setdefault("base_channels", 4)
    kwargs.setdefault("segformer_model_name", SEGFORMER)
    try:
        return SegformerUNetConditioned(**kwargs)
    except (OSError, ValueError) as exc:  # no local cache and no network
        pytest.skip(f"SegFormer weights unavailable: {exc}")


def _trainable(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_m7_contract():
    model = _m7()
    assert model.architecture_name == "segformer_unet_conditioned"
    assert model.accepts_conditions is True
    assert conditioning_inputs(model) == ("image", "preferences", "expert_ids")
    assert get_model_class("segformer_unet_conditioned") is SegformerUNetConditioned

    # The transformer is the encoder: no convolutional encoder stages exist.
    assert hasattr(model, "encoder")
    assert not hasattr(model, "enc1")
    assert not hasattr(model, "enc4")
    # No ADE20k decode head anywhere in the model.
    assert not hasattr(model, "decode_head")
    assert not any("decode_head" in name for name, _ in model.named_parameters())

    out = run_model(model, torch.rand(1, 3, 64, 64), torch.zeros(1, 7), torch.tensor([0]))
    assert out.shape == (1, 3, 64, 64)
    assert torch.all(out >= 0) and torch.all(out <= 1)


def test_m7_encoder_returns_four_hierarchical_stages():
    model = _m7()
    model.eval()
    with torch.no_grad():
        hidden = model.encode(torch.rand(2, 3, 256, 256))

    assert len(hidden) == 4
    assert [tuple(h.shape) for h in hidden] == [
        (2, 32, 64, 64),
        (2, 64, 32, 32),
        (2, 160, 16, 16),
        (2, 256, 8, 8),
    ]
    assert tuple(model.encoder_hidden_sizes) == (32, 64, 160, 256)


def test_m7_forward_matches_input_size_for_awkward_shapes():
    """Output must be the input resolution even when it is not a multiple of 32."""

    model = _m7()
    model.eval()
    with torch.no_grad():
        out = model(torch.rand(1, 3, 72, 88), torch.zeros(1, 7), torch.tensor([2]))
    assert out.shape == (1, 3, 72, 88)


def test_m7_batch_sizes_one_and_four():
    model = _m7()
    model.eval()
    for size in (1, 4):
        with torch.no_grad():
            out = run_model(
                model,
                torch.rand(size, 3, 64, 64),
                torch.randn(size, 7),
                torch.arange(size, dtype=torch.long) % 5,
            )
        assert out.shape == (size, 3, 64, 64)


def test_m7_frozen_encoder_is_frozen_and_stays_in_eval():
    model = _m7(encoder_trainable="frozen")
    assert model.encoder_trainable == "frozen"
    assert all(not p.requires_grad for p in model.encoder.parameters())
    assert model.encoder.training is False

    model.train()
    assert model.training is True
    assert model.encoder.training is False  # frozen features must be deterministic

    # A frozen optimiser group cannot exist, so nothing can update the backbone.
    groups = model.parameter_groups(encoder_lr=1e-5, decoder_lr=2e-4, weight_decay=1e-5)
    assert [group["name"] for group in groups] == ["decoder"]
    assert groups[0]["lr"] == pytest.approx(2e-4)


def test_m7_full_encoder_mode_is_trainable_with_its_own_lr():
    model = _m7(encoder_trainable="full")
    assert all(p.requires_grad for p in model.encoder.parameters())
    model.train()
    assert model.encoder.training is True

    groups = model.parameter_groups(encoder_lr=1e-5, decoder_lr=2e-4, weight_decay=1e-5)
    assert [group["name"] for group in groups] == ["encoder", "decoder"]
    assert groups[0]["lr"] == pytest.approx(1e-5)
    assert groups[1]["lr"] == pytest.approx(2e-4)
    # No parameter may appear in two groups.
    encoder_ids = {id(p) for p in groups[0]["params"]}
    decoder_ids = {id(p) for p in groups[1]["params"]}
    assert not encoder_ids & decoder_ids


def test_m7_partial_encoder_mode_unfreezes_only_later_stages():
    model = _m7(encoder_trainable="partial")
    stages = list(model.encoder.stages)
    assert len(stages) == 4
    for stage in stages[:2]:
        assert all(not p.requires_grad for p in stage.parameters())
    for stage in stages[2:]:
        assert all(p.requires_grad for p in stage.parameters())


def test_m7_rejects_unknown_encoder_mode():
    with pytest.raises(ValueError):
        # Constructed directly: _m7() would swallow ValueError as "weights unavailable".
        SegformerUNetConditioned(
            base_channels=4,
            segformer_model_name=SEGFORMER,
            encoder_trainable="half",
        )


def test_m7_conditioning_gradients_and_sensitivity():
    model = _m7()
    model.train()

    x = torch.rand(2, 3, 64, 64)
    y = torch.rand_like(x)
    mask = torch.ones(2, 1, 64, 64, dtype=torch.bool)
    prefs = torch.randn(2, 7)
    ids = torch.tensor([0, 4], dtype=torch.long)

    from colorengarde.training.losses import masked_l1_loss

    prediction = run_model(model, x, prefs, ids)
    masked_l1_loss(prediction, y, mask).backward()

    assert model.preference_encoder[0].weight.grad is not None
    assert model.preference_encoder[0].weight.grad.abs().sum() > 0
    assert model.expert_embedding.weight.grad is not None
    assert model.expert_embedding.weight.grad.abs().sum() > 0
    assert model.condition_projection[0].weight.grad is not None
    assert model.film1.affine[-1].weight.grad is not None
    assert model.proj4.weight.grad is not None
    assert model.output_conv.weight.grad is not None
    # Frozen encoder must not accumulate gradients.
    assert all(p.grad is None for p in model.encoder.parameters())

    model.eval()
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        base = run_model(model, x, prefs, ids)
        other_expert = run_model(model, x, prefs, torch.tensor([1, 1]))
        other_prefs = run_model(model, x, prefs * 1.5, ids)
    assert (base - other_expert).abs().mean().item() > 1e-4
    assert (base - other_prefs).abs().mean().item() > 1e-4


def test_m7_full_mode_encoder_receives_gradients():
    model = _m7(encoder_trainable="full")
    model.train()

    x = torch.rand(1, 3, 64, 64)
    prefs = torch.randn(1, 7)
    run_model(model, x, prefs, torch.tensor([3])).sum().backward()

    stages = list(model.encoder.stages)
    assert stages[-1].blocks[0].mlp.fc1.weight.grad is not None
    assert stages[-1].blocks[0].mlp.fc1.weight.grad.abs().sum() > 0
    assert model.film2.affine[-1].weight.grad is not None


def test_m7_parameter_count_against_m3():
    m3 = ConditionedUNet(base_channels=16)
    m7 = _m7(base_channels=16)

    # The pretrained encoder is frozen, so it is not part of the trainable budget.
    assert all(not p.requires_grad for p in m7.encoder.parameters())
    assert _trainable(m7) < _trainable(m3)
    # But the trainable decoder is heavier than M3's entire decoder chain.
    assert _trainable(m7) > 0.5 * _trainable(m3)
    assert sum(p.numel() for p in m7.parameters()) > _trainable(m3)


def test_m7_package_round_trip_and_inference(tmp_path):
    from colorengarde.inference.predictor import ColorGrader

    path = tmp_path / "segformer_unet.pt"
    model = _m7(base_channels=4)
    save_model_package(
        path,
        model,
        {
            "architecture_name": "segformer_unet_conditioned",
            "conditioning": "preference_expert_segformer_encoder",
            "base_channels": 4,
            "preference_dim": 7,
            "expert_count": 5,
            "condition_dim": 64,
            "segformer_model_name": SEGFORMER,
            "encoder_trainable": "frozen",
            "preference_mean": [0.0] * 7,
            "preference_std": [1.0] * 7,
        },
    )

    loaded, payload = load_model_package(path)
    assert payload["architecture_name"] == "segformer_unet_conditioned"
    assert isinstance(loaded, SegformerUNetConditioned)
    assert loaded.segformer_model_name == SEGFORMER
    assert loaded.encoder_trainable == "frozen"

    x = torch.rand(2, 3, 64, 64)
    prefs = torch.randn(2, 7)
    ids = torch.tensor([0, 3])
    with torch.no_grad():
        before = run_model(model, x, prefs, ids)
        after = run_model(loaded, x, prefs, ids)
    assert torch.allclose(before, after, atol=1e-6)

    grader = ColorGrader(path, device="cpu")
    assert grader.uses_preferences is True
    assert grader.uses_expert is True

    from PIL import Image

    image = Image.fromarray(np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8))
    prefs_dict = dict(zip(PREFERENCE_COLUMNS, [1.0, 10.0, 5200.0, 5.0, 12.0, 12.0, 3.0]))
    out_a = np.asarray(grader.predict(image, prefs_dict, "A"))
    out_e = np.asarray(grader.predict(image, prefs_dict, "E"))
    assert out_a.shape == out_e.shape == (32, 32, 3)
    assert not np.array_equal(out_a, out_e)


def test_m7_trains_through_trainer(tmp_path):
    model = _m7(base_channels=4)
    optimizer = torch.optim.AdamW(
        model.parameter_groups(encoder_lr=1e-5, decoder_lr=1e-3, weight_decay=1e-5),
        lr=1e-3,
    )

    def batch(size=2, side=32):
        return {
            "input": torch.rand(size, 3, side, side),
            "target": torch.rand(size, 3, side, side),
            "preferences": torch.randn(size, 7),
            "expert_id": torch.tensor([0, 4], dtype=torch.long)[:size],
            "valid_mask": torch.ones(size, 1, side, side, dtype=torch.bool),
        }

    film_before = model.film1.affine[-1].weight.detach().clone()
    trainer = FiveKTrainer(
        model=model,
        optimizer=optimizer,
        train_loader=[batch(), batch()],
        validation_loader=[batch()],
        device="cpu",
        config=TrainingConfig(
            architecture="segformer_unet_conditioned",
            base_channels=4,
            use_amp=False,
            patience=5,
        ),
        experiment=ExperimentConfig(
            num_epochs=1,
            output_dir=str(tmp_path),
            wandb=WandbConfig(enabled=False),
        ),
    )
    metadata = trainer.fit()

    assert len(metadata["history"]["validation_masked_l1"]) == 1
    checkpoint = torch.load(
        tmp_path / "best_checkpoint.pt", map_location="cpu", weights_only=False
    )
    assert checkpoint["architecture_name"] == "segformer_unet_conditioned"
    # Architecture metadata travels with the checkpoint.
    assert checkpoint["architecture_kwargs"]["segformer_model_name"] == SEGFORMER
    assert checkpoint["architecture_kwargs"]["encoder_trainable"] == "frozen"
    # The decoder is trained; the frozen encoder is untouched.
    assert not torch.equal(film_before, model.film1.affine[-1].weight.detach())
    assert all(p.grad is None for p in model.encoder.parameters())


def test_m7_leaves_existing_architectures_intact():
    m3 = ConditionedUNet(base_channels=4)
    m4 = SemanticConditionedUNet(base_channels=4, semantic_input_size=64)
    m6 = ExpertSemanticConditionedUNet(base_channels=4, semantic_input_size=64)

    assert conditioning_inputs(m3) == ("image", "preferences", "expert_ids")
    assert conditioning_inputs(m4) == ("image", "preferences", "expert_ids")
    assert conditioning_inputs(m6) == ("image", "expert_ids")

    assert m3.architecture_name == "conditioned_unet_film"
    assert m4.architecture_name == "semantic_conditioned_unet"
    assert m6.architecture_name == "expert_semantic_conditioned_unet"

    out = run_model(m3, torch.rand(1, 3, 32, 32), torch.zeros(1, 7), torch.tensor([1]))
    assert out.shape == (1, 3, 32, 32)


def test_m7_config_is_loadable_and_selects_the_new_architecture():
    from colorengarde.training.config import load_experiment_config

    spec = load_experiment_config("conf/train_segformer_unet.yaml")
    assert spec.hyperparams.architecture == "segformer_unet_conditioned"
    assert spec.hyperparams.encoder_trainable == "frozen"
    assert spec.hyperparams.patch_size == 256
    assert spec.hyperparams.batch_size == 4
    assert spec.hyperparams.learning_rate == pytest.approx(2e-4)
    assert spec.hyperparams.encoder_learning_rate == pytest.approx(1e-5)
    assert spec.experiment.output_dir == "outputs/experiments/notebook10_segformer_unet"
