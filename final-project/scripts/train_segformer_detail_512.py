"""Headless driver for the M7.1 @ 512 px + gradient-detail-loss experiment.

Same records, split, normalization, model and schedule as Notebook 10.1; the differences
are the ones encoded in the config file:

- ``patch_size``      crop size the decoder trains on
- ``detail_loss_weight``  weight of the |grad(pred) - grad(target)| term
- ``select_metric``   whether checkpoints follow L1 or the combined objective
- ``num_workers``     loader parallelism

Run it with::

    python scripts/train_segformer_detail_512.py

Environment overrides: FIVEK_CONFIG_PATH, FIVEK_OUTPUT_DIR, FIVEK_NUM_EPOCHS,
FIVEK_MAX_TRAIN_BATCHES, FIVEK_WANDB (1/0), FIVEK_PACKAGE_PATH.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from colorengarde.constants import EXPERT_TO_ID, PREFERENCE_COLUMNS
from colorengarde.data.dataset import FiveKConditionedDataset, make_dataloader
from colorengarde.data.manifest import load_training_frame
from colorengarde.data.normalization import PreferenceNormalization
from colorengarde.models.package import save_model_package
from colorengarde.models.registry import get_model_class, run_model
from colorengarde.training import FiveKTrainer, load_experiment_config
from colorengarde.training.config import ExperimentSpec
from colorengarde.training.metrics import batch_metrics, masked_gradient_l1


def find_project_root(start: Path) -> Path:
    start = start.resolve()
    for candidate in (start, *start.parents):
        if (candidate / "AGENTS.md").exists():
            return candidate
    return start


PROJECT_ROOT = Path(
    os.environ.get("FIVEK_PROJECT_ROOT", str(find_project_root(Path(__file__))))
).expanduser().resolve()

PREPROCESSED_MANIFEST = PROJECT_ROOT / "data/metadata/manifests/fivek_subset_preprocessed_manifest.csv"
SOURCE_METADATA_MANIFEST = PROJECT_ROOT / "data/metadata/manifests/fivek_available_subset_manifest.csv"
GROUP_SPLIT = PROJECT_ROOT / "data/metadata/manifests/fivek_subset_group_split.csv"
NORMALIZATION_PATH = PROJECT_ROOT / "data/metadata/control_schema/preference_normalization_v1.json"
CONFIG_PATH = Path(
    os.environ.get(
        "FIVEK_CONFIG_PATH",
        str(PROJECT_ROOT / "conf/train_segformer_unet_detail_512_detloss.yaml"),
    )
).expanduser()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def luma(array: np.ndarray) -> np.ndarray:
    return 0.2126 * array[..., 0] + 0.7152 * array[..., 1] + 0.0722 * array[..., 2]


def detail_energy(array: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Mean |gradient| of the luma channel — the sharpness proxy reported alongside L1."""
    y = luma(array)
    dx = np.abs(np.diff(y, axis=1))
    dy = np.abs(np.diff(y, axis=0))
    if mask is None:
        return float(dx.mean() + dy.mean())
    m = mask > 0
    return float(dx[m[:, 1:] & m[:, :-1]].mean() + dy[m[1:, :] & m[:-1, :]].mean())


def build_spec() -> ExperimentSpec:
    spec = load_experiment_config(CONFIG_PATH)
    if os.environ.get("FIVEK_OUTPUT_DIR"):
        spec = replace(
            spec,
            experiment=replace(
                spec.experiment,
                output_dir=str(Path(os.environ["FIVEK_OUTPUT_DIR"]).expanduser()),
            ),
        )
    if os.environ.get("FIVEK_NUM_EPOCHS"):
        spec = replace(
            spec,
            experiment=replace(spec.experiment, num_epochs=int(os.environ["FIVEK_NUM_EPOCHS"])),
        )
    if os.environ.get("FIVEK_MAX_TRAIN_BATCHES"):
        spec = replace(
            spec,
            hyperparams=replace(
                spec.hyperparams,
                max_train_batches=int(os.environ["FIVEK_MAX_TRAIN_BATCHES"]),
            ),
        )
    if os.environ.get("FIVEK_WANDB") is not None:
        enabled = os.environ["FIVEK_WANDB"].strip().lower() in {"1", "true", "yes", "y"}
        spec = replace(
            spec,
            experiment=replace(
                spec.experiment, wandb=replace(spec.experiment.wandb, enabled=enabled)
            ),
        )
    return spec


def main() -> None:
    spec = build_spec()
    hp = spec.hyperparams
    output_dir = Path(spec.experiment.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if output_dir.exists() and (output_dir / "experiment_summary.json").exists() and not os.environ.get("FIVEK_FORCE"):
        raise SystemExit(
            f"{output_dir} already holds a finished run; set FIVEK_FORCE=1 or pick another "
            "FIVEK_OUTPUT_DIR rather than silently overwriting it."
        )

    print(f"config      : {CONFIG_PATH}")
    print(f"output      : {output_dir}")
    print(
        f"architecture: {hp.architecture}  patch={hp.patch_size}  batch={hp.batch_size}  "
        f"epochs={spec.experiment.num_epochs}"
    )
    print(
        f"objective   : masked L1 + {hp.detail_loss_weight} * gradient L1  "
        f"(select on {hp.select_metric})"
    )
    print(f"loader      : num_workers={hp.num_workers}  device={DEVICE}")

    frame = load_training_frame(PREPROCESSED_MANIFEST, SOURCE_METADATA_MANIFEST, GROUP_SPLIT)
    train_frame = frame.loc[frame["split"] == "train"].reset_index(drop=True)
    val_frame = frame.loc[frame["split"] == "validation"].reset_index(drop=True)
    test_frame = frame.loc[frame["split"] == "test"].reset_index(drop=True)
    print(
        f"records     : {len(train_frame)} train / {len(val_frame)} val / {len(test_frame)} test "
        f"({train_frame['source_basename'].nunique()} train sources)"
    )

    if NORMALIZATION_PATH.is_file():
        normalization = PreferenceNormalization.load(NORMALIZATION_PATH)
        print(f"normalization: loaded {NORMALIZATION_PATH.name} (fitted on the training split)")
    else:
        normalization = PreferenceNormalization.fit(train_frame)
        print("normalization: fitted on this run's training rows")

    datasets = {
        "train": FiveKConditionedDataset(
            train_frame, PROJECT_ROOT, normalization.mean, normalization.std,
            hp.patch_size, random_crop=True,
        ),
        "validation": FiveKConditionedDataset(
            val_frame, PROJECT_ROOT, normalization.mean, normalization.std,
            hp.patch_size, random_crop=False,
        ),
        "test": FiveKConditionedDataset(
            test_frame, PROJECT_ROOT, normalization.mean, normalization.std,
            hp.patch_size, random_crop=False,
        ),
    }
    pin = DEVICE.type == "cuda"
    loaders = {
        name: make_dataloader(
            ds,
            batch_size=hp.batch_size,
            shuffle=(name == "train"),
            num_workers=hp.num_workers,
            pin_memory=pin,
            persistent_workers=hp.num_workers > 0,
        )
        for name, ds in datasets.items()
    }

    random.seed(hp.seed)
    np.random.seed(hp.seed)
    torch.manual_seed(hp.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(hp.seed)

    model_class = get_model_class(hp.architecture)
    kwargs = dict(
        base_channels=hp.base_channels,
        preference_dim=len(PREFERENCE_COLUMNS),
        expert_count=len(EXPERT_TO_ID),
        condition_dim=hp.condition_dim,
        segformer_model_name=hp.segformer_model_name,
        encoder_trainable=hp.encoder_trainable,
    )
    if hasattr(model_class, "detail_channels") or hp.architecture.endswith("detail_conditioned"):
        kwargs["detail_channels"] = hp.detail_channels
    model = model_class(**kwargs).to(DEVICE)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"parameters  : {trainable:,} trainable / {sum(p.numel() for p in model.parameters()):,} total")

    if hasattr(model, "parameter_groups"):
        groups = model.parameter_groups(
            encoder_lr=hp.encoder_learning_rate,
            decoder_lr=hp.learning_rate,
            weight_decay=hp.weight_decay,
        )
    else:
        groups = [
            {"params": [p for p in model.parameters() if p.requires_grad],
             "lr": hp.learning_rate, "weight_decay": hp.weight_decay}
        ]
    optimizer = torch.optim.AdamW(groups)

    trainer = FiveKTrainer(
        model=model,
        optimizer=optimizer,
        train_loader=loaders["train"],
        validation_loader=loaders["validation"],
        device=DEVICE,
        config=hp,
        experiment=spec.experiment,
    )
    metadata = trainer.fit()

    best_path = trainer.output_dir / "best_checkpoint.pt"
    if not best_path.is_file():
        raise RuntimeError("No best checkpoint was saved")
    payload = torch.load(best_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    history = pd.DataFrame(
        {
            "epoch": range(1, len(trainer.history["train_masked_l1"]) + 1),
            "train_masked_l1": trainer.history["train_masked_l1"],
            "train_masked_detail_l1": trainer.history["train_masked_detail_l1"],
            "val_masked_l1": trainer.history["validation_masked_l1"],
            "val_masked_detail_l1": trainer.history["validation_masked_detail_l1"],
            "val_selection": trainer.history["validation_selection"],
            "val_masked_psnr_db": trainer.history["validation_psnr"],
            "learning_rate": trainer.history["learning_rate"],
            "epoch_seconds": trainer.history["epoch_seconds"],
        }
    )
    history.to_csv(output_dir / "training_history.csv", index=False)
    print(f"best epoch  : {trainer.best_epoch} (selection {trainer.best_validation_loss:.5f}, "
          f"best L1 {trainer.best_validation_l1:.5f})")
    print(f"epoch time  : {history['epoch_seconds'].mean():.1f} s mean")

    # --- held-out test evaluation -------------------------------------------------
    test_metrics = trainer.evaluate(loaders["test"])

    rows, energies = [], []
    with torch.inference_mode():
        for batch in loaders["test"]:
            image = batch["input"].to(DEVICE, non_blocking=True)
            with torch.autocast("cuda", enabled=hp.use_amp and DEVICE.type == "cuda"):
                prediction = run_model(
                    model,
                    image,
                    batch["preferences"].to(DEVICE),
                    batch["expert_id"].to(DEVICE),
                )
            target = batch["target"].to(DEVICE)
            mask = batch["valid_mask"].to(DEVICE)
            for index in range(image.shape[0]):
                l1, psnr = batch_metrics(
                    prediction[index : index + 1], target[index : index + 1],
                    mask[index : index + 1],
                )
                detail = float(
                    masked_gradient_l1(
                        prediction[index : index + 1], target[index : index + 1],
                        mask[index : index + 1],
                    ).cpu()
                )
                pred_np = prediction[index].float().cpu().permute(1, 2, 0).numpy()
                target_np = target[index].float().cpu().permute(1, 2, 0).numpy()
                mask_np = mask[index, 0].float().cpu().numpy()
                pred_energy = detail_energy(pred_np, mask_np)
                target_energy = detail_energy(target_np, mask_np)
                energies.append(
                    {"pred_detail_energy": pred_energy,
                     "target_detail_energy": target_energy,
                     "detail_ratio": pred_energy / max(target_energy, 1e-9)}
                )
                rows.append(
                    {
                        "sample_id": batch["sample_id"][index],
                        "source_basename": batch["source_basename"][index],
                        "expert": batch["expert"][index],
                        "masked_l1": l1,
                        "masked_psnr_db": psnr,
                        "masked_detail_l1": detail,
                    }
                )

    test_results = pd.concat([pd.DataFrame(rows), pd.DataFrame(energies)], axis=1)
    test_results.to_csv(output_dir / "test_per_sample_metrics.csv", index=False)
    by_expert = test_results.groupby("expert").agg(
        pairs=("sample_id", "count"),
        mean_masked_l1=("masked_l1", "mean"),
        mean_masked_detail_l1=("masked_detail_l1", "mean"),
        mean_detail_ratio=("detail_ratio", "mean"),
        mean_masked_psnr_db=("masked_psnr_db", "mean"),
    )
    by_expert.to_csv(output_dir / "test_per_expert_metrics.csv")

    detail_ratio = float(test_results["detail_ratio"].mean())
    print()
    print("=== held-out test ===")
    print(f"masked L1        : {test_metrics['masked_l1']:.5f}")
    print(f"masked detail L1 : {test_metrics['masked_detail_l1']:.5f}")
    print(f"PSNR             : {test_metrics['psnr']:.2f} dB")
    print(f"detail retained  : {detail_ratio * 100:.1f}% of the target's gradient energy")
    print(by_expert.round(5).to_string())

    package_path = Path(
        os.environ.get(
            "FIVEK_PACKAGE_PATH",
            str(PROJECT_ROOT / "outputs/checkpoints/best_segformer_unet_detail_512_package.pt"),
        )
    ).expanduser()
    save_model_package(
        package_path,
        model,
        {
            "architecture_name": hp.architecture,
            "architecture_kwargs": model.architecture_kwargs,
            "base_channels": hp.base_channels,
            # Flattened as well: load_model_package reads these top-level keys, and the
            # UI/CLI load a package without the code that produced it.
            "preference_dim": len(PREFERENCE_COLUMNS),
            "expert_count": len(EXPERT_TO_ID),
            "condition_dim": hp.condition_dim,
            "segformer_model_name": hp.segformer_model_name,
            "encoder_trainable": hp.encoder_trainable,
            "detail_channels": hp.detail_channels,
            "preference_feature_order": list(PREFERENCE_COLUMNS),
            "expert_id_mapping": EXPERT_TO_ID,
            "preference_mean": normalization.mean.tolist(),
            "preference_std": normalization.std.tolist(),
            "maximum_image_dimension": 1024,
            "patch_size": hp.patch_size,
            "detail_loss_weight": hp.detail_loss_weight,
            "checkpoint_selection_metric": hp.select_metric,
            "dataset_manifest_version": "fivek_subset_preprocessed_manifest",
        },
    )

    summary = {
        "experiment": "notebook10_2_segformer_unet_detail_512_detloss",
        "config_path": str(CONFIG_PATH),
        "architecture": hp.architecture,
        "patch_size": hp.patch_size,
        "batch_size": hp.batch_size,
        "num_workers": hp.num_workers,
        "detail_loss_weight": hp.detail_loss_weight,
        "select_metric": hp.select_metric,
        "train_pairs": len(train_frame),
        "validation_pairs": len(val_frame),
        "test_pairs": len(test_frame),
        "train_sources": int(train_frame["source_basename"].nunique()),
        "best_epoch": int(trainer.best_epoch),
        "best_validation_selection": float(trainer.best_validation_loss),
        "best_validation_masked_l1": float(trainer.best_validation_l1),
        "test_masked_l1": float(test_metrics["masked_l1"]),
        "test_masked_detail_l1": float(test_metrics["masked_detail_l1"]),
        "test_masked_psnr_db": float(test_metrics["psnr"]),
        "test_detail_ratio": detail_ratio,
        "mean_epoch_seconds": float(history["epoch_seconds"].mean()),
        "trainable_parameters": int(trainable),
        "package_path": str(package_path),
        "wandb_url": metadata.get("wandb_url"),
    }
    (output_dir / "experiment_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"package          : {package_path}")
    print(f"summary          : {output_dir / 'experiment_summary.json'}")


if __name__ == "__main__":
    main()
