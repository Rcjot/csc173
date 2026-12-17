"""Reusable FiveK conditioning trainer."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..constants import EXPERT_TO_ID, PREFERENCE_COLUMNS
from .config import (
    ExperimentConfig,
    ExperimentSpec,
    TrainingConfig,
    WandbConfig,
    config_as_dict,
    load_experiment_config,
)
from .losses import combined_loss
from .metrics import batch_metrics, masked_gradient_l1

__all__ = [
    "ExperimentConfig",
    "ExperimentSpec",
    "FiveKTrainer",
    "TrainingConfig",
    "WandbConfig",
]


class FiveKTrainer:
    def __init__(
        self,
        model,
        optimizer,
        train_loader,
        validation_loader,
        device,
        config: TrainingConfig | dict | str | Path | None = None,
        output_dir: str | Path | None = None,
        experiment: ExperimentConfig | dict | str | Path | None = None,
    ):
        """Create a trainer.

        ``config`` and ``experiment`` accept a dataclass, a plain dict, or a path to
        a YAML file (e.g. ``"conf/train.yaml"``), which fills both blocks.
        ``output_dir`` overrides ``experiment.output_dir`` when given.
        """
        spec = self._coerce_spec(config, experiment, output_dir)

        self.model = model
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.validation_loader = validation_loader
        self.device = torch.device(device)
        self.experiment = spec.experiment
        self.config = spec.hyperparams
        self.output_dir = Path(self.experiment.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3
        )
        self.history: dict[str, list[float]] = {
            "train_masked_l1": [],
            "train_psnr": [],
            "train_masked_detail_l1": [],
            "validation_masked_l1": [],
            "validation_psnr": [],
            "validation_masked_detail_l1": [],
            "validation_selection": [],
            "learning_rate": [],
            "epoch_seconds": [],
        }
        # ``best_validation_loss`` is the *selection score* (see ``select_metric``);
        # ``best_validation_l1`` records the lowest plain masked L1 seen, so a combined
        # objective never silently redefines a column other tools read.
        self.best_validation_loss = float("inf")
        self.best_validation_l1 = float("inf")
        self.best_epoch = 0

        # Weights & Biases run state, populated by _init_wandb().
        self._wandb = None
        self._wandb_run = None
        self._wandb_url: str | None = None
        self._preview_batch: dict[str, torch.Tensor] | None = None

        self._set_seed(self.config.seed)

    @staticmethod
    def _coerce_spec(
        config: TrainingConfig | dict | str | Path | None,
        experiment: ExperimentConfig | dict | str | Path | None,
        output_dir: str | Path | None,
    ) -> ExperimentSpec:
        spec: ExperimentSpec | None = None

        # A path (or path-like string) configures both blocks from YAML.
        for candidate in (config, experiment):
            if isinstance(candidate, (str, Path)):
                spec = load_experiment_config(candidate)
                break

        hyperparams = spec.hyperparams if spec else TrainingConfig()
        if isinstance(config, TrainingConfig):
            hyperparams = config
        elif isinstance(config, dict):
            hyperparams = TrainingConfig(**config)

        run_config = spec.experiment if spec else ExperimentConfig()
        if isinstance(experiment, ExperimentConfig):
            run_config = experiment
        elif isinstance(experiment, dict):
            run_config = ExperimentConfig(**experiment)

        if output_dir is not None:
            run_config = ExperimentConfig(
                num_epochs=run_config.num_epochs,
                output_dir=str(output_dir),
                wandb=run_config.wandb,
            )

        return ExperimentSpec(experiment=run_config, hyperparams=hyperparams)

    @property
    def wandb_url(self) -> str | None:
        """URL of the active W&B run, or None when logging is off."""
        return self._wandb_url

    @staticmethod
    def _set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    # ------------------------------------------------------------------
    # Weights & Biases logging
    # ------------------------------------------------------------------

    def _init_wandb(self) -> bool:
        """Start a W&B run. Returns True when logging is active."""
        settings = self.experiment.wandb
        if not settings.enabled:
            return False

        try:
            import wandb
        except ImportError:
            print(
                "[wandb] enabled in config but the package is missing; "
                "install with `pip install -e .[experiment]` or `pip install wandb`."
            )
            return False

        self._wandb = wandb
        run = wandb.init(
            project=settings.project,
            entity=settings.entity,
            name=settings.run_name,
            tags=list(settings.tags) or None,
            notes=settings.notes or None,
            mode=settings.mode,
            dir=str(self.output_dir),
            config={
                "experiment": asdict(self.experiment),
                "hyperparams": asdict(self.config),
            },
            settings=wandb.Settings(console="wrap", console_multipart=True),
        )
        self._wandb_run = run
        self._wandb_url = (
            getattr(run, "url", None) or getattr(run, "get_url", lambda: None)()
        )
        print(f"[wandb] run {run.name} -> {self._wandb_url}")
        return True

    def _finish_wandb(self) -> None:
        if self._wandb is None or self._wandb_run is None:
            return
        try:
            self._wandb_run.summary["best_epoch"] = self.best_epoch
            self._wandb_run.summary["best_validation_masked_l1"] = (
                self.best_validation_loss
            )
            self._wandb.finish()
        finally:
            self._wandb = None
            self._wandb_run = None

    def _log_wandb(self, payload: dict[str, Any], epoch: int) -> None:
        if self._wandb is None:
            return
        if self._preview_batch is not None and self._should_log_images(epoch):
            panel = self._preview_panel(self._preview_batch)
            if panel is not None:
                payload["val/preview"] = panel
        self._wandb.log(payload, step=epoch)

    def _should_log_images(self, epoch: int) -> bool:
        settings = self.experiment.wandb
        if not settings.log_images:
            return False
        return epoch == 1 or epoch % max(int(settings.image_interval), 1) == 0

    def _preview_panel(self, batch: dict[str, torch.Tensor]) -> Any:
        """W&B image panel of input | target | prediction."""
        wandb = self._wandb
        if wandb is None or self._wandb_run is None:
            return None

        limit = max(int(self.experiment.wandb.image_max_items), 1)
        image = batch["input"][:limit].detach().float().cpu()
        target = batch["target"][:limit].detach().float().cpu()
        prediction = batch["prediction"][:limit].detach().float().cpu()
        images = []
        for index in range(image.shape[0]):
            row = torch.cat(
                [
                    image[index : index + 1],
                    target[index : index + 1],
                    prediction[index : index + 1],
                ],
                dim=-1,
            )
            array = np.clip(row[0].permute(1, 2, 0).numpy(), 0.0, 1.0)
            images.append(
                wandb.Image(
                    (array * 255.0).astype(np.uint8),
                    caption=f"input | target | prediction (sample {index})",
                )
            )
        return images

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self) -> dict:
        self.model.to(self.device)
        scaler = torch.amp.GradScaler(
            "cuda", enabled=self.config.use_amp and self.device.type == "cuda"
        )
        stale_epochs = 0
        best_path = self.output_dir / "best_checkpoint.pt"

        use_wandb = self._init_wandb()
        try:
            for epoch in range(1, self.experiment.num_epochs + 1):
                epoch_start = time.perf_counter()

                train_start = time.perf_counter()
                train_metrics = self._train_epoch(scaler, epoch)
                train_seconds = time.perf_counter() - train_start

                validation_start = time.perf_counter()
                validation_metrics = self.evaluate(self.validation_loader)
                validation_seconds = time.perf_counter() - validation_start

                epoch_seconds = time.perf_counter() - epoch_start
                learning_rate = float(self.optimizer.param_groups[0]["lr"])
                selection = float(validation_metrics["selection"])
                self.scheduler.step(selection)

                self.history["train_masked_l1"].append(train_metrics["masked_l1"])
                self.history["train_psnr"].append(train_metrics["psnr"])
                self.history["train_masked_detail_l1"].append(
                    train_metrics["masked_detail_l1"]
                )
                self.history["validation_masked_l1"].append(
                    validation_metrics["masked_l1"]
                )
                self.history["validation_psnr"].append(validation_metrics["psnr"])
                self.history["validation_masked_detail_l1"].append(
                    validation_metrics["masked_detail_l1"]
                )
                self.history["validation_selection"].append(selection)
                self.history["learning_rate"].append(learning_rate)
                self.history["epoch_seconds"].append(epoch_seconds)

                self.best_validation_l1 = min(
                    self.best_validation_l1, float(validation_metrics["masked_l1"])
                )
                improvement = self.best_validation_loss - selection
                if improvement > self.config.min_delta:
                    self.best_validation_loss = selection
                    self.best_epoch = epoch
                    stale_epochs = 0
                    self.save_checkpoint(
                        best_path, epoch, validation_metrics, selection
                    )
                else:
                    stale_epochs += 1

                print(
                    f"Epoch {epoch}/{self.experiment.num_epochs} | "
                    f"train l1 {train_metrics['masked_l1']:.5f} | "
                    f"val l1 {validation_metrics['masked_l1']:.5f} | "
                    f"val detail {validation_metrics['masked_detail_l1']:.5f} | "
                    f"val psnr {validation_metrics['psnr']:.2f} | "
                    f"lr {learning_rate:.2e} | {epoch_seconds:.1f}s"
                )

                if use_wandb:
                    self._log_wandb(
                        {
                            "epoch": epoch,
                            "train/masked_l1": train_metrics["masked_l1"],
                            "train/psnr": train_metrics["psnr"],
                            "train/masked_detail_l1": train_metrics["masked_detail_l1"],
                            "val/masked_l1": validation_metrics["masked_l1"],
                            "val/psnr": validation_metrics["psnr"],
                            "val/masked_detail_l1": validation_metrics["masked_detail_l1"],
                            "val/selection": selection,
                            "val/best_masked_l1": self.best_validation_l1,
                            "val/best_selection": self.best_validation_loss,
                            "metrics/learning_rate": learning_rate,
                            "time/train_seconds": train_seconds,
                            "time/val_seconds": validation_seconds,
                            "time/epoch_seconds": epoch_seconds,
                        },
                        epoch=epoch,
                    )

                (self.output_dir / "history.json").write_text(
                    json.dumps(self.history, indent=2), encoding="utf-8"
                )
                if stale_epochs >= self.config.patience:
                    print(
                        f"Early stopping at epoch {epoch}: no improvement for {stale_epochs} epochs."
                    )
                    break
        finally:
            self._finish_wandb()

        metadata = {
            "best_epoch": self.best_epoch,
            # Selection score of the saved checkpoint (masked L1 unless select_metric
            # says otherwise) and the lowest plain masked L1 seen, kept separate.
            "best_validation_selection": self.best_validation_loss,
            "checkpoint_selection_metric": str(self.config.select_metric),
            "best_validation_masked_l1": self.best_validation_l1,
            "history": self.history,
            "training_config": asdict(self.config),
            "experiment_config": config_as_dict(
                ExperimentSpec(self.experiment, self.config)
            ),
            "preference_feature_order": list(PREFERENCE_COLUMNS),
            "expert_id_mapping": EXPERT_TO_ID,
            "wandb_url": self._wandb_url,
        }
        (self.output_dir / "experiment_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        return metadata

    def _train_epoch(self, scaler, epoch: int) -> dict:
        self.model.train()
        self._preview_batch = None
        l1_total = psnr_total = detail_total = weight_total = 0.0
        detail_weight = float(self.config.detail_loss_weight)
        for batch_index, batch in enumerate(self.train_loader):
            if (
                self.config.max_train_batches is not None
                and batch_index >= self.config.max_train_batches
            ):
                break
            image = batch["input"].to(self.device, non_blocking=True)
            target = batch["target"].to(self.device, non_blocking=True)
            preferences = batch["preferences"].to(self.device, non_blocking=True)
            expert_ids = batch["expert_id"].to(self.device, non_blocking=True)
            mask = batch["valid_mask"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                "cuda", enabled=self.config.use_amp and self.device.type == "cuda"
            ):
                from ..models.registry import run_model

                prediction = run_model(self.model, image, preferences, expert_ids)
                loss = combined_loss(prediction, target, mask, detail_weight)
            scaler.scale(loss).backward()
            scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            scaler.step(self.optimizer)
            scaler.update()

            l1, psnr = batch_metrics(prediction, target, mask)
            detail = float(masked_gradient_l1(prediction, target, mask).detach().cpu())
            weight = len(batch["input"])
            l1_total += l1 * weight
            psnr_total += psnr * weight
            detail_total += detail * weight
            weight_total += weight
        return {
            "masked_l1": l1_total / max(weight_total, 1.0),
            "psnr": psnr_total / max(weight_total, 1.0),
            "masked_detail_l1": detail_total / max(weight_total, 1.0),
            "epoch": epoch,
        }

    def evaluate(self, loader) -> dict:
        self.model.eval()
        l1_total = psnr_total = detail_total = weight_total = 0.0
        detail_weight = float(self.config.detail_loss_weight)
        with torch.inference_mode():
            for batch_index, batch in enumerate(loader):
                image = batch["input"].to(self.device, non_blocking=True)
                target = batch["target"].to(self.device, non_blocking=True)
                preferences = batch["preferences"].to(self.device, non_blocking=True)
                expert_ids = batch["expert_id"].to(self.device, non_blocking=True)
                mask = batch["valid_mask"].to(self.device, non_blocking=True)
                with torch.autocast(
                    "cuda", enabled=self.config.use_amp and self.device.type == "cuda"
                ):
                    from ..models.registry import run_model

                    prediction = run_model(self.model, image, preferences, expert_ids)
                l1, psnr = batch_metrics(prediction, target, mask)
                detail = float(masked_gradient_l1(prediction, target, mask).cpu())
                weight = len(batch["input"])
                l1_total += l1 * weight
                psnr_total += psnr * weight
                detail_total += detail * weight
                weight_total += weight

                # Keep the first validation batch for W&B image panels.
                if batch_index == 0 and self.experiment.wandb.log_images:
                    limit = max(int(self.experiment.wandb.image_max_items), 1)
                    self._preview_batch = {
                        "input": image[:limit].detach().cpu(),
                        "target": target[:limit].detach().cpu(),
                        "prediction": prediction[:limit].detach().cpu(),
                    }
        masked_l1_mean = l1_total / max(weight_total, 1.0)
        masked_detail_mean = detail_total / max(weight_total, 1.0)
        # Same quantity the training objective optimises, so checkpoint selection cannot
        # prefer a smoother image just because L1 likes it.
        selection = (
            masked_l1_mean
            if self.config.select_metric == "masked_l1"
            else masked_l1_mean + detail_weight * masked_detail_mean
        )
        return {
            "masked_l1": masked_l1_mean,
            "psnr": psnr_total / max(weight_total, 1.0),
            "masked_detail_l1": masked_detail_mean,
            "selection": selection,
        }

    def save_checkpoint(
        self,
        path: str | Path,
        epoch: int,
        validation_metrics: dict[str, float],
        selection_score: float,
    ) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "architecture_name": getattr(
                self.model, "architecture_name", self.config.architecture
            ),
            "base_channels": int(
                getattr(self.model, "base_channels", self.config.base_channels)
            ),
            "preference_feature_order": list(PREFERENCE_COLUMNS),
            "expert_id_mapping": EXPERT_TO_ID,
            "preference_mean": getattr(self.model, "preference_mean", [0.0] * 7),
            "preference_std": getattr(self.model, "preference_std", [1.0] * 7),
            "epoch": epoch,
            "best_epoch": epoch,
            "validation_masked_l1": float(validation_metrics["masked_l1"]),
            "validation_masked_detail_l1": float(
                validation_metrics.get("masked_detail_l1", float("nan"))
            ),
            "validation_selection": float(selection_score),
            "selection_metric": str(self.config.select_metric),
            "detail_loss_weight": float(self.config.detail_loss_weight),
            "training_config": asdict(self.config),
            "experiment_config": asdict(self.experiment),
            "random_seed": self.config.seed,
            "wandb_url": self._wandb_url,
        }
        # Architecture-specific constructor keywords (e.g. the SegFormer backbone name
        # and encoder trainability) so a bare checkpoint can be rebuilt without the
        # notebook that produced it.
        architecture_kwargs = getattr(self.model, "architecture_kwargs", None)
        if architecture_kwargs:
            payload["architecture_kwargs"] = dict(architecture_kwargs)
        torch.save(payload, path)

    def load_checkpoint(self, path: str | Path) -> dict:
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model_state_dict"])
        if "optimizer_state_dict" in payload:
            self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        return payload
