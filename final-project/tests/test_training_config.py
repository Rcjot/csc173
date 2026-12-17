import json

import pytest
import torch

from colorengarde.models import ConditionedUNet
from colorengarde.training.config import (
    ExperimentConfig,
    ExperimentSpec,
    TrainingConfig,
    WandbConfig,
    load_experiment_config,
)
from colorengarde.training.trainer import FiveKTrainer


def _batch(size: int = 2, side: int = 32) -> dict[str, torch.Tensor]:
    return {
        "input": torch.rand(size, 3, side, side),
        "target": torch.rand(size, 3, side, side),
        "preferences": torch.randn(size, 7),
        "expert_id": torch.tensor([0] * size, dtype=torch.long),
        "valid_mask": torch.ones(size, 1, side, side, dtype=torch.bool),
    }


def test_repository_config_loads():
    spec = load_experiment_config("conf/train.yaml")

    assert isinstance(spec, ExperimentSpec)
    assert isinstance(spec.experiment, ExperimentConfig)
    assert isinstance(spec.hyperparams, TrainingConfig)
    # Structural checks only: these values are meant to be tuned per run.
    assert spec.experiment.num_epochs >= 1
    assert spec.experiment.output_dir
    assert isinstance(spec.experiment.wandb.enabled, bool)
    assert spec.experiment.wandb.project
    assert spec.hyperparams.patch_size > 0
    assert spec.hyperparams.base_channels > 0
    assert spec.hyperparams.learning_rate > 0
    assert spec.hyperparams.architecture in {
        "conditioned_unet_film", "image_only_unet", "semantic_conditioned_unet"
    }


def test_wandb_is_disabled_unless_configured():
    # Dataclass default keeps side effects off; the repo YAML may enable it deliberately.
    assert load_experiment_config().experiment.wandb.enabled is False
    assert isinstance(load_experiment_config("conf/train.yaml").experiment.wandb.enabled, bool)


def test_bare_config_name_resolves_under_conf():
    from colorengarde.training.config import resolve_config_path

    def must_resolve(name):
        resolved = resolve_config_path(name)
        assert resolved is not None
        return resolved

    resolved = must_resolve("train")
    assert resolved.name == "train.yaml"
    assert resolved.resolve() == must_resolve("conf/train.yaml").resolve()


def test_unknown_key_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("experiment:\n  num_epochs: 3\n  typo_key: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_experiment_config(path)


def test_missing_config_file_raises():
    with pytest.raises(FileNotFoundError):
        load_experiment_config("conf/does_not_exist.yaml")


def test_training_loop_writes_history_and_metadata(tmp_path):
    model = ConditionedUNet(base_channels=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batches = [_batch(), _batch()]

    trainer = FiveKTrainer(
        model=model,
        optimizer=optimizer,
        train_loader=batches,
        validation_loader=batches,
        device="cpu",
        config=TrainingConfig(base_channels=4, use_amp=False, patience=5),
        experiment=ExperimentConfig(
            num_epochs=2, output_dir=str(tmp_path), wandb=WandbConfig(enabled=False)
        ),
    )

    metadata = trainer.fit()

    assert len(metadata["history"]["validation_masked_l1"]) == 2
    assert metadata["best_epoch"] >= 1
    assert metadata["wandb_url"] is None
    assert metadata["preference_feature_order"][0] == "pref_exposure"
    assert (tmp_path / "history.json").exists()
    assert (tmp_path / "best_checkpoint.pt").exists()

    saved = json.loads(
        (tmp_path / "experiment_metadata.json").read_text(encoding="utf-8")
    )
    assert saved["experiment_config"]["experiment"]["num_epochs"] == 2


def test_wandb_offline_run_writes_local_files(tmp_path):
    """`offline` mode exercises the full logging path without network access."""
    pytest.importorskip("wandb")
    model = ConditionedUNet(base_channels=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batches = [_batch()]
    trainer = FiveKTrainer(
        model=model,
        optimizer=optimizer,
        train_loader=batches,
        validation_loader=batches,
        device="cpu",
        config=TrainingConfig(base_channels=4, use_amp=False),
        experiment=ExperimentConfig(
            num_epochs=2,
            output_dir=str(tmp_path),
            wandb=WandbConfig(
                enabled=True,
                project="color-engarde-test",
                mode="offline",
                image_interval=1,
            ),
        ),
    )

    metadata = trainer.fit()

    assert (tmp_path / "wandb").exists()
    assert metadata["wandb_url"] is None
    assert trainer._wandb is None  # run finished
    saved = json.loads(
        (tmp_path / "experiment_metadata.json").read_text(encoding="utf-8")
    )
    assert saved["experiment_config"]["experiment"]["wandb"]["enabled"] is True


def test_every_committed_config_loads_and_shares_the_schema():
    """Each conf/*.yaml must resolve through the same schema and name a real architecture.

    Notebooks differ only in `architecture`/`output_dir`/W&B metadata; a config with a
    missing or extra key would silently change how a run is trained.
    """
    from dataclasses import asdict, fields
    from pathlib import Path

    from colorengarde.models.registry import MODEL_REGISTRY

    paths = sorted(Path("conf").glob("*.yaml"))
    assert paths, "no configuration files found under conf/"

    hyperparam_keys = {f.name for f in fields(TrainingConfig)}
    experiment_keys = {f.name for f in fields(ExperimentConfig)}

    architectures = set()
    for path in paths:
        spec = load_experiment_config(str(path))
        assert set(asdict(spec.hyperparams)) == hyperparam_keys, path
        assert set(asdict(spec.experiment)) == experiment_keys, path
        assert spec.hyperparams.architecture in MODEL_REGISTRY, (path, spec.hyperparams.architecture)
        architectures.add(spec.hyperparams.architecture)

    # The ladder notebooks are expected to have a config each; this catches a notebook
    # that is migrated in code but left without a YAML (or vice versa).
    for expected in (
        "conditioned_unet_film",
        "expert_conditioned_unet",
        "expert_semantic_conditioned_unet",
        "image_only_unet",
        "semantic_conditioned_unet",
    ):
        assert expected in architectures, f"no conf/*.yaml selects {expected}"
