"""Model architecture registry and forward dispatch."""

from __future__ import annotations

from typing import Type

import torch
import torch.nn as nn

from .unet import (
    ConditionedUNet,
    ExpertConditionedUNet,
    ExpertSemanticConditionedUNet,
    ImageOnlyUNet,
    SemanticConditionedUNet,
)
from .segformer_unet import SegformerUNetConditioned
from .segformer_unet_detail import SegformerUNetDetailConditioned

MODEL_REGISTRY: dict[str, Type[nn.Module]] = {
    "conditioned_unet_film": ConditionedUNet,
    "image_only_unet": ImageOnlyUNet,
    "expert_conditioned_unet": ExpertConditionedUNet,
    "expert_semantic_conditioned_unet": ExpertSemanticConditionedUNet,
    "semantic_conditioned_unet": SemanticConditionedUNet,
    "segformer_unet_conditioned": SegformerUNetConditioned,
    "segformer_unet_detail_conditioned": SegformerUNetDetailConditioned,
}

# What a fully conditioned model consumes. Classes predating ``conditioning_inputs``
# keep working: ``accepts_conditions = False`` means image-only, anything else is
# assumed fully conditioned.
CONDITIONED_INPUTS = ("image", "preferences", "expert_ids")


def get_model_class(name: str) -> Type[nn.Module]:
    try:
        return MODEL_REGISTRY[name]
    except KeyError as exc:
        raise ValueError(f"Unknown model architecture: {name}") from exc


def conditioning_inputs(model: nn.Module) -> tuple[str, ...]:
    """Return the input names a model consumes, in forward-argument order."""
    declared = getattr(model, "conditioning_inputs", None)
    if declared is not None:
        return tuple(declared)
    if getattr(model, "accepts_conditions", True) is False:
        return ("image",)
    return CONDITIONED_INPUTS


def run_model(
    model: nn.Module,
    image: torch.Tensor,
    preferences: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Call any registered model through one interface.

    Supported shapes:

    - ``(image,)``                          plain U-Net
    - ``(image, expert_ids)``               expert-only conditioning
    - ``(image, preferences, expert_ids)``  preference + expert (FiLM), and the
      semantic variant that subclasses it

    Unused arguments are dropped rather than passed and ignored, so a model that
    cannot accept preferences fails loudly if it is ever asked to.
    """
    inputs = conditioning_inputs(model)
    needs_preferences = "preferences" in inputs
    needs_expert = "expert_ids" in inputs

    if needs_preferences and preferences is None:
        raise ValueError(
            f"{type(model).__name__} needs preferences and expert ids, "
            "but preferences was None"
        )
    if needs_expert and expert_ids is None:
        raise ValueError(
            f"{type(model).__name__} needs an expert id, but expert_ids was None"
        )

    if needs_preferences:
        return model(image, preferences, expert_ids)
    if needs_expert:
        return model(image, expert_ids)
    return model(image)
