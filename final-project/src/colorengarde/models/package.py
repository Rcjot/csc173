"""Model package save/load and compatibility validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch

from ..constants import EXPERT_TO_ID
from .registry import get_model_class


REQUIRED_PACKAGE_KEYS = {
    "model_state_dict", "architecture_name", "base_channels",
    "preference_feature_order", "expert_id_mapping", "preference_mean", "preference_std",
}


def save_model_package(path: str | Path, model: torch.nn.Module, package: Mapping) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(package)
    payload["model_state_dict"] = model.state_dict()
    payload.setdefault("architecture_name", "conditioned_unet_film")
    payload.setdefault("preference_feature_order", [
        "pref_exposure", "pref_contrast", "pref_temperature", "pref_tint",
        "pref_shadows", "pref_vibrance", "pref_saturation",
    ])
    payload.setdefault("expert_id_mapping", {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4})
    torch.save(payload, path)


def load_model_package(path: str | Path, device: str | torch.device = "cpu"):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location=device, weights_only=False)
    missing = REQUIRED_PACKAGE_KEYS.difference(payload)
    if missing:
        raise ValueError(f"Incompatible model package; missing keys: {sorted(missing)}")
    architecture = str(payload["architecture_name"])
    model_class = get_model_class(architecture)
    kwargs: dict[str, Any] = dict(base_channels=int(payload["base_channels"]))
    # The trainer's checkpoints record constructor keywords under ``architecture_kwargs``;
    # packages saved by ``scripts/train_segformer_detail_512.py`` also flatten them to the
    # keys below. Accept either shape so a package written from a checkpoint still loads.
    architecture_kwargs = payload.get("architecture_kwargs") or {}

    def _meta(key: str, default: Any = None) -> Any:
        value = payload.get(key)
        if value is None:
            value = architecture_kwargs.get(key, default)
        return value

    expert_only = architecture in {
        "expert_conditioned_unet",
        "expert_semantic_conditioned_unet",
    }
    if expert_only:
        # Expert-only models: no preference encoder and no FiLM condition width.
        kwargs.update(
            expert_count=int(payload.get("expert_count", len(EXPERT_TO_ID))),
            expert_embedding_dim=int(payload.get("expert_embedding_dim", 32)),
        )
    elif architecture != "image_only_unet":
        kwargs.update(
            preference_dim=int(payload.get("preference_dim", 7)),
            expert_count=int(payload.get("expert_count", 5)),
            condition_dim=int(payload.get("condition_dim", 64)),
        )
    if "semantic" in architecture:
        if _meta("segformer_model_name") is None:
            raise ValueError(
                "Semantic model package missing required key: 'segformer_model_name'"
            )
        kwargs["segformer_model_name"] = str(_meta("segformer_model_name"))
        if _meta("semantic_input_size") is not None:
            kwargs["semantic_input_size"] = int(_meta("semantic_input_size"))
    if architecture.startswith("segformer_unet"):
        # The transformer encoder is rebuilt from its hub name; its weights are in the
        # state dict, but the module structure has to be constructed first.
        if _meta("segformer_model_name") is None:
            raise ValueError(
                "SegFormer U-Net package missing required key: 'segformer_model_name'"
            )
        kwargs["segformer_model_name"] = str(_meta("segformer_model_name"))
        kwargs["encoder_trainable"] = str(_meta("encoder_trainable", "frozen"))
    if architecture == "segformer_unet_detail_conditioned":
        # The detail pathway width is architectural: it changes the refine-block shapes.
        kwargs["detail_channels"] = int(_meta("detail_channels", 8))
    model = model_class(**kwargs)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return model, payload
