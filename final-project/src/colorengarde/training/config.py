"""Typed experiment configuration loaded from YAML.

Mirrors the ``conf/`` layout used by the TRACERS project: a single YAML file with
an ``experiment`` block (run-level settings, including W&B) and a ``hyperparams``
block (model/optimisation settings). The schema is a structured OmegaConf config,
so unknown keys and wrong types fail loudly instead of being ignored.

Usage::

    from colorengarde.training.config import load_experiment_config

    spec = load_experiment_config("conf/train.yaml")
    spec.experiment.num_epochs      # int
    spec.experiment.wandb.enabled   # bool
    spec.hyperparams.learning_rate  # float
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

from omegaconf import DictConfig, OmegaConf

CONFIG_DIR_NAME = "conf"
DEFAULT_CONFIG_NAME = "train.yaml"


@dataclass(frozen=True)
class WandbConfig:
    """Weights & Biases run settings (``experiment.wandb``)."""

    enabled: bool = False
    project: str = "color-engarde"
    entity: str | None = None
    run_name: str | None = None
    mode: Literal["online", "offline", "disabled"] = "online"
    tags: list[str] = field(default_factory=list)
    notes: str = ""
    # Log a side-by-side input/target/prediction panel during training.
    log_images: bool = True
    image_interval: int = 10
    image_max_items: int = 4


@dataclass(frozen=True)
class ExperimentConfig:
    """Run-level settings (``experiment``)."""

    num_epochs: int = 80
    output_dir: str = "outputs/training/conditioned_unet"
    wandb: WandbConfig = field(default_factory=WandbConfig)


@dataclass(frozen=True)
class TrainingConfig:
    """Model and optimisation settings (``hyperparams``)."""

    architecture: Literal[
        "conditioned_unet_film",
        "expert_conditioned_unet",
        "expert_semantic_conditioned_unet",
        "image_only_unet",
        "segformer_unet_conditioned",
        "segformer_unet_detail_conditioned",
        "semantic_conditioned_unet",
    ] = "conditioned_unet_film"
    patch_size: int = 256
    base_channels: int = 16
    condition_dim: int = 64
    detail_channels: int = 8
    batch_size: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 1e-5
    patience: int = 12
    min_delta: float = 1e-4
    use_amp: bool = True
    seed: int = 42
    num_workers: int = 0
    max_train_batches: int | None = None
    # SegFormer-backbone settings; ignored by the convolutional architectures.
    segformer_model_name: str = "nvidia/segformer-b0-finetuned-ade-512-512"
    encoder_trainable: Literal["frozen", "partial", "full"] = "frozen"
    encoder_learning_rate: float = 1e-5
    # Gradient-domain objective. 0.0 keeps the original pure masked-L1 run reproducible;
    # a positive value adds `weight * |∇pred − ∇target|` to the loss, which is the term
    # that makes lost high-frequency detail expensive instead of free.
    detail_loss_weight: float = 0.0
    # Which validation quantity drives checkpointing and the LR plateau: the plain
    # masked L1 (original behaviour) or the same combined objective used for training.
    select_metric: Literal["masked_l1", "combined"] = "masked_l1"

    def __post_init__(self) -> None:
        if not 0.0 <= float(self.detail_loss_weight) <= 1.0:
            raise ValueError(
                "detail_loss_weight must be in [0, 1], got "
                f"{self.detail_loss_weight!r}"
            )
        # ``Literal`` is only enforced by OmegaConf for YAML; a plain dict (tests,
        # scripts) would otherwise accept a typo and silently select on masked L1.
        if str(self.select_metric) not in ("masked_l1", "combined"):
            raise ValueError(
                "select_metric must be 'masked_l1' or 'combined', got "
                f"{self.select_metric!r}"
            )
        if int(self.patch_size) <= 0 or int(self.patch_size) % 16:
            raise ValueError(
                f"patch_size must be a positive multiple of 16, got {self.patch_size!r}"
            )


@dataclass(frozen=True)
class ExperimentSpec:
    """Root configuration object matching the YAML file layout."""

    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    hyperparams: TrainingConfig = field(default_factory=TrainingConfig)


def resolve_config_path(path: str | Path | None = None) -> Path | None:
    """Resolve a config path, falling back to ``<project_root>/conf/<name>``."""

    if path is None:
        return None

    candidate = Path(path)
    if candidate.exists():
        return candidate

    from ..project import find_project_root

    root = find_project_root()
    for suffix in ("", ".yaml", ".yml"):
        for base in (root / CONFIG_DIR_NAME, root):
            probe = base / f"{path}{suffix}"
            if probe.exists():
                return probe
    raise FileNotFoundError(f"Configuration file not found: {path}")


def load_experiment_config(path: str | Path | None = None) -> ExperimentSpec:
    """Load and validate an experiment configuration.

    ``path=None`` returns the dataclass defaults. Unknown keys, wrong types and
    malformed YAML raise instead of silently producing a half-configured run.
    """

    structured = OmegaConf.structured(ExperimentSpec)
    resolved_path = resolve_config_path(path)
    if resolved_path is None:
        return cast(ExperimentSpec, OmegaConf.to_object(structured))

    try:
        loaded = OmegaConf.load(str(resolved_path))
    except Exception as error:
        raise ValueError(
            f"Could not parse configuration {resolved_path}: {error}"
        ) from error

    if not isinstance(loaded, DictConfig):
        raise TypeError(
            f"Configuration {resolved_path} must be a YAML mapping, got {type(loaded).__name__}"
        )

    try:
        merged = OmegaConf.merge(structured, loaded)
    except Exception as error:
        raise ValueError(f"Invalid configuration {resolved_path}: {error}") from error

    OmegaConf.resolve(merged)
    return cast(ExperimentSpec, OmegaConf.to_object(merged))


def config_as_dict(spec: ExperimentSpec) -> dict[str, Any]:
    """Plain nested dict for logging (W&B config, metadata JSON, checkpoints)."""

    return asdict(spec)


def format_config(spec: ExperimentSpec) -> str:
    """Resolved YAML text, for CLI echo and run logs."""

    return OmegaConf.to_yaml(OmegaConf.structured(spec))
