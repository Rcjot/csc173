"""M7.1: SegFormer encoder + conditioned decoder with a high-resolution detail skip."""

import numpy as np
import pytest
import torch

from colorengarde.constants import PREFERENCE_COLUMNS
from colorengarde.models import (
    ConditionedUNet,
    SegformerUNetConditioned,
    SegformerUNetDetailConditioned,
)
from colorengarde.models.package import load_model_package, save_model_package
from colorengarde.models.registry import conditioning_inputs, get_model_class, run_model
from colorengarde.training import FiveKTrainer
from colorengarde.training.config import ExperimentConfig, TrainingConfig, WandbConfig

SEGFORMER = "nvidia/segformer-b0-finetuned-ade-512-512"


def _m71(**kwargs) -> SegformerUNetDetailConditioned:
    """Build M7.1, skipping when the pretrained encoder is unavailable."""

    kwargs.setdefault("base_channels", 4)
    kwargs.setdefault("segformer_model_name", SEGFORMER)
    try:
        return SegformerUNetDetailConditioned(**kwargs)
    except (OSError, ValueError) as exc:  # no local cache and no network
        pytest.skip(f"SegFormer weights unavailable: {exc}")


def _trainable(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_m71_contract():
    model = _m71()
    assert model.architecture_name == "segformer_unet_detail_conditioned"
    assert isinstance(model, SegformerUNetConditioned)  # additive rung over M7
    assert model.accepts_conditions is True
    assert conditioning_inputs(model) == ("image", "preferences", "expert_ids")
    assert get_model_class("segformer_unet_detail_conditioned") is SegformerUNetDetailConditioned

    # The detail pathway exists; SegFormer remains the primary encoder.
    assert hasattr(model, "detail_half") and hasattr(model, "detail_full")
    assert hasattr(model, "encoder")
    assert not hasattr(model, "enc1")
    assert not any("decode_head" in name for name, _ in model.named_parameters())

    for size in (1, 4):
        with torch.no_grad():
            out = run_model(
                model,
                torch.rand(size, 3, 64, 64),
                torch.randn(size, 7),
                torch.arange(size, dtype=torch.long) % 5,
            )
        assert out.shape == (size, 3, 64, 64)
        assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


def test_m71_keeps_the_m7_decoder_and_film_contract():
    m7 = SegformerUNetConditioned(base_channels=4)
    m71 = _m71(base_channels=4)

    # Same decoder module names as M7 (fusion + refine + output), same FiLM set.
    for name in ("proj1", "proj2", "proj3", "proj4", "bottleneck", "fuse1", "fuse2", "fuse3"):
        assert hasattr(m71, name), name
        assert hasattr(m7, name), name
    film_names = {name for name, module in m71.named_modules() if type(module).__name__ == "FiLM"}
    m7_film_names = {name for name, module in m7.named_modules() if type(module).__name__ == "FiLM"}
    assert film_names == m7_film_names, "M7.1 must not add or remove FiLM stages"
    # The detail branch itself is unconditioned.
    assert not any(name.startswith("detail_") for name in film_names)


def test_m71_detail_features_are_fused_at_half_and_full_resolution():
    model = _m71(base_channels=4)
    model.eval()

    inputs_seen: dict[str, tuple] = {}
    outputs_seen: dict[str, tuple] = {}

    def _record(name):
        # Must return None: a forward hook that returns a value *replaces* the output.
        def hook(module, inputs, output):
            inputs_seen[name] = tuple(inputs[0].shape)
            outputs_seen[name] = tuple(output.shape)

        return hook

    hooks = [
        getattr(model, name).register_forward_hook(_record(name))
        for name in ("refine_mid", "refine_full")
    ]

    height = width = 64
    with torch.no_grad():
        out = run_model(
            model,
            torch.rand(1, 3, height, width),
            torch.zeros(1, 7),
            torch.tensor([1]),
        )
    for hook in hooks:
        hook.remove()

    c1 = model.decoder_channels[-1]
    wd = model.detail_channels

    # refine_mid is fed at H/2 and refine_full at H, both with decoder + detail channels.
    assert inputs_seen["refine_mid"] == (1, c1 + wd, height // 2, width // 2)
    assert inputs_seen["refine_full"] == (1, c1 + wd, height, width)
    assert outputs_seen["refine_mid"] == (1, c1, height // 2, width // 2)
    assert outputs_seen["refine_full"] == (1, c1, height, width)

    with torch.no_grad():
        detail_half = model.detail_half(torch.rand(1, 3, height, width))
        detail_full = model.detail_full(torch.rand(1, 3, height, width))
    assert detail_half.shape == (1, wd, height // 2, width // 2)
    assert detail_full.shape == (1, wd, height, width)
    assert out.shape == (1, 3, height, width)


def test_m71_output_matches_awkward_input_size():
    model = _m71()
    model.eval()
    with torch.no_grad():
        out = model(torch.rand(1, 3, 72, 88), torch.zeros(1, 7), torch.tensor([2]))
    assert out.shape == (1, 3, 72, 88)


def test_m71_gradients_reach_detail_decoder_and_conditioning_only():
    model = _m71()
    model.train()
    assert model.encoder.training is False  # frozen encoder stays in eval

    from colorengarde.training.losses import masked_l1_loss

    x = torch.rand(2, 3, 64, 64)
    y = torch.rand_like(x)
    mask = torch.ones(2, 1, 64, 64, dtype=torch.bool)

    def grad_sum(module: torch.nn.Module) -> float:
        total = 0.0
        for parameter in module.parameters():
            if parameter.grad is not None:
                total += float(parameter.grad.abs().sum())
        return total

    prediction = run_model(model, x, torch.randn(2, 7), torch.tensor([0, 4]))
    masked_l1_loss(prediction, y, mask).backward()

    assert grad_sum(model.detail_half) > 0, "detail_half received no gradient"
    assert grad_sum(model.detail_full) > 0, "detail_full received no gradient"
    assert grad_sum(model.refine_mid) > 0
    assert grad_sum(model.refine_full) > 0
    assert model.preference_encoder[0].weight.grad is not None
    assert model.expert_embedding.weight.grad is not None
    assert model.film1.affine[-1].weight.grad is not None
    assert model.output_conv.weight.grad is not None
    assert all(p.grad is None for p in model.encoder.parameters())


def test_m71_conditioning_still_changes_the_prediction():
    model = _m71()
    model.eval()
    x = torch.rand(2, 3, 64, 64)
    prefs = torch.randn(2, 7)
    ids = torch.tensor([0, 4])
    with torch.no_grad():
        base = run_model(model, x, prefs, ids)
        other_expert = run_model(model, x, prefs, torch.tensor([1, 1]))
        other_prefs = run_model(model, x, prefs * 1.5, ids)
    assert (base - other_expert).abs().mean().item() > 1e-4
    assert (base - other_prefs).abs().mean().item() > 1e-4


def test_m71_parameter_delta_is_only_the_detail_pathway():
    m7 = SegformerUNetConditioned(base_channels=16)
    m71 = _m71(base_channels=16)

    # Measured, locked: detail convs + the two widened refine inputs.
    assert _trainable(m71) - _trainable(m7) == 6256
    # The added pathway is a rounding error against the frozen backbone.
    assert (_trainable(m71) - _trainable(m7)) < 0.01 * _trainable(m7)
    assert all(not p.requires_grad for p in m71.encoder.parameters())
    assert sum(p.numel() for p in m71.parameters()) > _trainable(m7)


def test_m71_rejects_nonpositive_detail_width():
    with pytest.raises(ValueError):
        SegformerUNetDetailConditioned(
            base_channels=4,
            segformer_model_name=SEGFORMER,
            detail_channels=0,
        )


def test_m71_package_round_trip_and_inference(tmp_path):
    from colorengarde.inference.predictor import ColorGrader

    path = tmp_path / "segformer_unet_detail.pt"
    model = _m71(base_channels=4, detail_channels=6)
    save_model_package(
        path,
        model,
        {
            "architecture_name": "segformer_unet_detail_conditioned",
            "conditioning": "preference_expert_segformer_encoder_detail_skip",
            "base_channels": 4,
            "preference_dim": 7,
            "expert_count": 5,
            "condition_dim": 64,
            "detail_channels": 6,
            "segformer_model_name": SEGFORMER,
            "encoder_trainable": "frozen",
            "preference_mean": [0.0] * 7,
            "preference_std": [1.0] * 7,
        },
    )

    loaded, payload = load_model_package(path)
    assert payload["architecture_name"] == "segformer_unet_detail_conditioned"
    assert isinstance(loaded, SegformerUNetDetailConditioned)
    assert loaded.detail_channels == 6  # restored from the package, not defaulted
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


def test_m71_and_m7_packages_coexist(tmp_path):
    m7 = SegformerUNetConditioned(base_channels=4)
    m71 = _m71(base_channels=4)
    common = {
        "base_channels": 4,
        "preference_dim": 7,
        "expert_count": 5,
        "condition_dim": 64,
        "segformer_model_name": SEGFORMER,
        "encoder_trainable": "frozen",
        "preference_mean": [0.0] * 7,
        "preference_std": [1.0] * 7,
    }
    m7_path = tmp_path / "m7.pt"
    m71_path = tmp_path / "m71.pt"
    save_model_package(m7_path, m7, {"architecture_name": "segformer_unet_conditioned", **common})
    save_model_package(
        m71_path, m71, {"architecture_name": "segformer_unet_detail_conditioned", "detail_channels": 8, **common}
    )

    loaded_m7, payload_m7 = load_model_package(m7_path)
    loaded_m71, payload_m71 = load_model_package(m71_path)
    assert type(loaded_m7) is SegformerUNetConditioned
    assert type(loaded_m71) is SegformerUNetDetailConditioned
    assert payload_m7["architecture_name"] != payload_m71["architecture_name"]
    # M7 has no detail modules; M7.1 keeps the narrower M7 refine blocks.
    assert not hasattr(loaded_m7, "detail_half")
    assert loaded_m7.refine_full.block[0].in_channels == m7.decoder_channels[-1]
    assert loaded_m71.refine_full.block[0].in_channels == m71.decoder_channels[-1] + 8


def test_m71_trains_through_trainer(tmp_path):
    model = _m71(base_channels=4)
    optimizer = torch.optim.AdamW(
        model.parameter_groups(encoder_lr=1e-5, decoder_lr=1e-3, weight_decay=1e-5), lr=1e-3
    )

    def batch(size=2, side=32):
        return {
            "input": torch.rand(size, 3, side, side),
            "target": torch.rand(size, 3, side, side),
            "preferences": torch.randn(size, 7),
            "expert_id": torch.tensor([0, 4], dtype=torch.long)[:size],
            "valid_mask": torch.ones(size, 1, side, side, dtype=torch.bool),
        }

    detail_before = model.detail_full.block[0].weight.detach().clone()
    trainer = FiveKTrainer(
        model=model,
        optimizer=optimizer,
        train_loader=[batch(), batch()],
        validation_loader=[batch()],
        device="cpu",
        config=TrainingConfig(
            architecture="segformer_unet_detail_conditioned",
            base_channels=4,
            detail_channels=8,
            use_amp=False,
            patience=5,
        ),
        experiment=ExperimentConfig(
            num_epochs=1, output_dir=str(tmp_path), wandb=WandbConfig(enabled=False)
        ),
    )
    metadata = trainer.fit()

    assert len(metadata["history"]["validation_masked_l1"]) == 1
    checkpoint = torch.load(tmp_path / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    assert checkpoint["architecture_name"] == "segformer_unet_detail_conditioned"
    assert checkpoint["architecture_kwargs"]["detail_channels"] == 8
    assert checkpoint["architecture_kwargs"]["segformer_model_name"] == SEGFORMER
    # The detail pathway is trained; the frozen encoder is untouched.
    assert not torch.equal(detail_before, model.detail_full.block[0].weight.detach())
    assert all(p.grad is None for p in model.encoder.parameters())


def test_m71_has_no_semantic_branch_to_break():
    from colorengarde.inference.semantic_preview import supports_semantic_preview

    model = _m71()
    # M7.1 uses SegFormer as an encoder, so there are no ADE20k class probabilities and
    # the semantic preview correctly reports itself unavailable.
    assert supports_semantic_preview(model) is False


def test_m71_config_is_loadable_and_selects_the_new_architecture():
    from colorengarde.training.config import load_experiment_config

    spec = load_experiment_config("conf/train_segformer_unet_detail.yaml")
    assert spec.hyperparams.architecture == "segformer_unet_detail_conditioned"
    assert spec.hyperparams.encoder_trainable == "frozen"
    assert spec.hyperparams.detail_channels == 8
    assert spec.hyperparams.patch_size == 256
    assert spec.hyperparams.batch_size == 4
    assert spec.hyperparams.learning_rate == pytest.approx(2e-4)
    assert spec.experiment.output_dir == "outputs/experiments/notebook10_1_segformer_unet_detail"


def test_m3_and_m7_are_untouched_by_m71():
    m3 = ConditionedUNet(base_channels=4)
    m7 = SegformerUNetConditioned(base_channels=4)
    assert m3.architecture_name == "conditioned_unet_film"
    assert m7.architecture_name == "segformer_unet_conditioned"
    assert not hasattr(m7, "detail_half")
    assert m7.refine_full.block[0].in_channels == m7.decoder_channels[-1]
    out = run_model(m3, torch.rand(1, 3, 32, 32), torch.zeros(1, 7), torch.tensor([1]))
    assert out.shape == (1, 3, 32, 32)
