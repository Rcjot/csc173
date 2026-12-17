"""M6: expert-conditioned semantic U-Net ``f(X, E)``."""

import numpy as np
import pytest
import torch

from colorengarde.constants import PREFERENCE_COLUMNS
from colorengarde.models import (
    ConditionedUNet,
    ExpertConditionedUNet,
    ExpertSemanticConditionedUNet,
    ImageOnlyUNet,
    SemanticConditionedUNet,
)
from colorengarde.models.package import load_model_package, save_model_package
from colorengarde.models.registry import conditioning_inputs, get_model_class, run_model
from colorengarde.training import FiveKTrainer
from colorengarde.training.config import ExperimentConfig, TrainingConfig, WandbConfig

SEGFORMER = "nvidia/segformer-b0-finetuned-ade-512-512"


def _m6(**kwargs) -> ExpertSemanticConditionedUNet:
    """Build M6, skipping the test when the frozen SegFormer weights are unavailable."""
    kwargs.setdefault("base_channels", 4)
    kwargs.setdefault("segformer_model_name", SEGFORMER)
    kwargs.setdefault("semantic_input_size", 128)
    try:
        model = ExpertSemanticConditionedUNet(**kwargs)
    except (OSError, ValueError) as exc:  # no local cache and no network
        pytest.skip(f"SegFormer weights unavailable: {exc}")
    return model


def _trainable(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_m6_contract():
    model = _m6()
    assert model.architecture_name == "expert_semantic_conditioned_unet"
    assert model.accepts_conditions is True
    assert conditioning_inputs(model) == ("image", "expert_ids")
    assert get_model_class("expert_semantic_conditioned_unet") is ExpertSemanticConditionedUNet

    # Same encoder/decoder/output as every other variant, plus the shared semantic branch.
    for name in ("enc1", "enc2", "enc3", "enc4", "bottleneck", "dec1", "dec4", "output_conv"):
        assert hasattr(model, name), name
    for name in ("semantic_model", "semantic_projection", "semantic_fusion"):
        assert hasattr(model, name), name

    # No preference pathway at all.
    assert not hasattr(model, "preference_encoder")
    assert not hasattr(model, "film")
    assert not hasattr(model, "condition_projection")

    out = run_model(model, torch.rand(2, 3, 64, 64), None, torch.tensor([0, 4]))
    assert out.shape == (2, 3, 64, 64)
    assert torch.all(out >= 0) and torch.all(out <= 1)


def test_m6_segfomer_branch_is_frozen():
    model = _m6()
    assert all(not p.requires_grad for p in model.semantic_model.parameters())

    model.train()
    assert model.training is True
    assert model.semantic_model.training is False  # stays in eval for the prior

    # The optimiser built from trainable parameters can never touch the prior.
    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert not trainable_ids & {id(p) for p in model.semantic_model.parameters()}


def test_m6_fuses_prior_into_encoder_one_only():
    model = _m6()
    model.eval()
    x = torch.rand(1, 3, 64, 64)
    e = torch.tensor([2])
    b = model.base_channels
    num_labels = int(model.semantic_model.config.num_labels)

    with torch.no_grad():
        zero_prior = torch.zeros(1, num_labels, *x.shape[-2:])
        model.get_semantic_features = lambda image: zero_prior  # type: ignore[method-assign]
        produced = model(x, e)
        conditioned = model._expert_input(x, e)
        manual = model._decode(
            model.semantic_fusion(
                torch.cat([model.enc1(conditioned), model.semantic_projection(zero_prior)], dim=1)
            )
        )

    assert torch.allclose(produced, manual, atol=1e-6)
    assert model.semantic_projection[0].out_channels == b
    assert model.semantic_fusion[0].in_channels == 2 * b


def test_m6_expert_conditioning_is_the_m1_mechanism():
    m1 = ExpertConditionedUNet(base_channels=4)
    m6 = _m6()
    m6.expert_embedding.load_state_dict(m1.expert_embedding.state_dict())
    m6.expert_gain.load_state_dict(m1.expert_gain.state_dict())
    m6.expert_bias.load_state_dict(m1.expert_bias.state_dict())

    x = torch.rand(3, 3, 32, 32)
    ids = torch.tensor([0, 2, 4])
    assert torch.equal(m6._expert_input(x, ids), m1._expert_input(x, ids))

    # Identity at initialisation: the semantic model starts as the plain U-Net path.
    gain, bias = m6.expert_transform(ids)
    assert torch.allclose(gain, torch.ones_like(gain)) and torch.allclose(bias, torch.zeros_like(bias))


def test_m6_parameter_budget():
    m0 = ImageOnlyUNet(base_channels=16)
    m1 = ExpertConditionedUNet(base_channels=16)
    m4 = SemanticConditionedUNet(base_channels=16)
    m6 = _m6(base_channels=16)

    # M6 = M1 + the shared encoder-1 semantic branch (projection + fusion), nothing else.
    assert _trainable(m6) - _trainable(m1) == 2992
    assert _trainable(m6) > _trainable(m1)
    # ... and it stays well below the fully conditioned semantic model (no FiLM/prefs).
    assert _trainable(m6) < _trainable(m4)
    assert _trainable(m4) - _trainable(m6) == 98170
    assert _trainable(m0) < _trainable(m1)


def test_m6_keeps_m4_behaviour():
    from colorengarde.models.unet import FiLM

    m4 = SemanticConditionedUNet(base_channels=4)
    # M4 still consumes preferences through FiLM and still expects three inputs.
    assert isinstance(m4, ConditionedUNet)
    assert hasattr(m4, "preference_encoder")
    assert any(isinstance(module, FiLM) for module in m4.modules())
    assert conditioning_inputs(m4) == ("image", "preferences", "expert_ids")
    out = run_model(m4, torch.rand(1, 3, 32, 32), torch.zeros(1, len(PREFERENCE_COLUMNS)), torch.tensor([1]))
    assert out.shape == (1, 3, 32, 32)


def test_m6_package_round_trip_and_inference(tmp_path):
    from colorengarde.inference.predictor import ColorGrader

    path = tmp_path / "expert_semantic.pt"
    model = _m6(base_channels=4)
    # Freshly initialised models use the identity expert transform, so make the
    # embedding/expert gains distinct before saving to prove the path survives the
    # package round-trip.
    with torch.no_grad():
        dim = model.expert_embedding.weight.shape[1]
        model.expert_embedding.weight.copy_(torch.eye(dim)[: model.expert_count] * 0.5)
        model.expert_gain.weight.normal_(0.0, 0.1)
        model.expert_gain.bias.zero_()
    save_model_package(
        path,
        model,
        {
            "architecture_name": "expert_semantic_conditioned_unet",
            "conditioning": "expert_only_semantic",
            "base_channels": 4,
            "expert_count": 5,
            "expert_embedding_dim": 32,
            "segformer_model_name": SEGFORMER,
            "semantic_input_size": 128,
            "preference_mean": [0.0] * 7,
            "preference_std": [1.0] * 7,
        },
    )

    loaded, payload = load_model_package(path)
    assert payload["architecture_name"] == "expert_semantic_conditioned_unet"
    assert isinstance(loaded, ExpertSemanticConditionedUNet)
    assert loaded.semantic_input_size == 128

    grader = ColorGrader(path, device="cpu")
    assert grader.uses_expert is True
    assert grader.uses_preferences is False

    from PIL import Image

    image = Image.fromarray(np.random.default_rng(0).integers(0, 255, (24, 32, 3), dtype=np.uint8))
    out_a = np.asarray(grader.predict(image, None, "A"))
    out_e = np.asarray(grader.predict(image, None, "E"))
    assert out_a.shape == out_e.shape
    # Same image, different expert id: the conditioning path must be live.
    assert not np.array_equal(out_a, out_e)


def test_m6_trains_through_trainer(tmp_path):
    model = _m6(base_channels=4, semantic_input_size=64)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-3
    )

    def batch(size=2, side=32):
        return {
            "input": torch.rand(size, 3, side, side),
            "target": torch.rand(size, 3, side, side),
            "preferences": torch.randn(size, 7),
            "expert_id": torch.tensor([0, 4], dtype=torch.long)[:size],
            "valid_mask": torch.ones(size, 1, side, side, dtype=torch.bool),
        }

    gain_before = model.expert_gain.weight.detach().clone()
    trainer = FiveKTrainer(
        model=model,
        optimizer=optimizer,
        train_loader=[batch(), batch()],
        validation_loader=[batch()],
        device="cpu",
        config=TrainingConfig(
            architecture="expert_semantic_conditioned_unet",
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
    checkpoint = torch.load(tmp_path / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    assert checkpoint["architecture_name"] == "expert_semantic_conditioned_unet"
    # The expert path is trained; the frozen prior is untouched.
    assert not torch.equal(gain_before, model.expert_gain.weight.detach())
    assert all(p.grad is None for p in model.semantic_model.parameters())


def test_ui_labels_m6_as_expert_only_semantic():
    from colorengarde.ui.gradio_app import (
        EXPERT_LABELS,
        EXPERT_SEMANTIC_LABEL,
        EXPERT_SEMANTIC_RESULT_NOTE,
        color_grade_all_experts,
    )

    class _Predictor:
        def __init__(self):
            from types import SimpleNamespace

            self.package = {"architecture_name": "expert_semantic_conditioned_unet"}
            self.model = SimpleNamespace(conditioning_inputs=("image", "expert_ids"))
            self.calls = []

        def predict(self, image, preferences, expert):
            self.calls.append((preferences, expert))
            return np.zeros((4, 4, 3), dtype=np.uint8)

    predictor = _Predictor()
    from PIL import Image

    gallery, status = color_grade_all_experts(
        Image.fromarray(np.full((8, 8, 3), 128, dtype=np.uint8)), {}, predictor=predictor
    )
    assert len(gallery) == len(EXPERT_LABELS)
    assert [prefs for prefs, _ in predictor.calls] == [None] * len(EXPERT_LABELS)
    assert status == EXPERT_SEMANTIC_RESULT_NOTE
    assert "expert-only semantic" in status
    assert EXPERT_SEMANTIC_LABEL == "Expert-only semantic"
