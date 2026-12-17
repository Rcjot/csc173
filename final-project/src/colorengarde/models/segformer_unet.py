"""M7: SegFormer-B0 hierarchical encoder with a conditioned convolutional decoder.

Unlike the semantic-prior variants (M4/M5/M6), which keep the convolutional U-Net
backbone and fuse a frozen ADE20k prior into encoder stage 1, this model *replaces*
the convolutional encoder. Every image feature comes from the pretrained transformer
backbone; the only convolutional stack is the decoder that reconstructs the RGB image.

Shape trace for a ``256 x 256`` crop (SegFormer-B0: patch size 4, three 2x stages)::

    image           [B, 3, 256, 256]
    stage 1         [B,  32,  64,  64]
    stage 2         [B,  64,  32,  32]
    stage 3         [B, 160,  16,  16]
    stage 4         [B, 256,   8,   8]
    decoder         upsample + fuse 4 -> 3 -> 2 -> 1 -> 128 -> 256
    prediction      [B, 3, 256, 256]

The ADE20k decode head is never instantiated: the backbone is loaded as a plain
:class:`transformers.SegformerModel`, so there are no segmentation logits anywhere in
the forward path and no unused head parameters in the state dict.
"""

from __future__ import annotations

import torch

import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerModel

from .unet import DoubleConv, FiLM

DEFAULT_SEGFORMER_ENCODER = "nvidia/segformer-b0-finetuned-ade-512-512"
ENCODER_TRAINABILITY_MODES = ("frozen", "partial", "full")


def _load_encoder(model_name: str) -> SegformerModel:
    """Load the SegFormer backbone without its ADE20k decode head.

    ``SegformerModel`` drops ``decode_head.*``, so Transformers prints a load report
    listing those keys as UNEXPECTED. That is the intended behaviour here, not a
    problem with the checkpoint; silence just that message so a model build does not
    dump ~190 lines into the notebook. A genuine key mismatch still fails at
    ``load_state_dict`` time.
    """

    import logging

    # ``transformers.modeling_utils`` prints the UNEXPECTED ``decode_head.*`` keys;
    # ``transformers.distributed.tensor_parallel`` warns that the model was not sharded.
    # Neither is a problem for this single-GPU model, and both are emitted on every
    # construction, so quiet them for the duration of the load only. A genuine key
    # mismatch still fails at ``load_state_dict`` time.
    names = ("transformers.modeling_utils", "transformers.distributed.tensor_parallel")
    loggers = [logging.getLogger(name) for name in names]
    previous_levels = [logger.level for logger in loggers]
    for logger in loggers:
        logger.setLevel(logging.ERROR)
    try:
        return SegformerModel.from_pretrained(model_name)
    finally:
        for logger, level in zip(loggers, previous_levels):
            logger.setLevel(level)


def _encoder_stage_modules(encoder: nn.Module) -> list[nn.Module]:
    """Return the encoder's four hierarchical stages, across Transformers versions.

    Transformers >= 5 exposes ``SegformerModel.stages`` as a ``ModuleList`` of four
    ``SegformerStage`` modules (patch embedding + transformer blocks + norm). 4.x used
    ``SegformerModel.encoder`` with parallel ``patch_embeddings`` / ``block`` lists.
    Returning an empty list is not an error for free-form use; ``partial`` mode raises
    instead of silently freezing everything.
    """

    stages = getattr(encoder, "stages", None)
    if stages is not None:
        return list(stages)

    inner = getattr(encoder, "encoder", None)
    if inner is not None:
        patch_embeddings = getattr(inner, "patch_embeddings", None)
        blocks = getattr(inner, "block", None)
        if patch_embeddings is not None and blocks is not None:
            pairs: list[nn.Module] = []
            for patch_embedding, block in zip(patch_embeddings, blocks):
                pairs.append(patch_embedding)
                pairs.append(block)
            return pairs

    return []


class SegformerUNetConditioned(nn.Module):
    """``f(X, P, E)`` with a SegFormer-B0 transformer encoder and a conv decoder.

    Conditioning is the M3 mechanism, unchanged in structure: an MLP over the seven
    Develop preferences plus a learned expert embedding are concatenated and projected
    to one joint ``condition_dim`` vector, which drives FiLM modulation
    ``F' = gamma(c) * F + beta(c)`` at every decoder stage (the bottleneck and all four
    fusion outputs) rather than only at the input.

    The encoder is pretrained on ADE20k but only its *features* are used. It is frozen
    by default; ``encoder_trainable="full"`` trains it, and ``"partial"`` unfreezes the
    two later stages. Frozen mode also keeps the backbone in ``eval()`` so dropout in
    the transformer blocks cannot make features non-deterministic.
    """

    architecture_name = "segformer_unet_conditioned"
    accepts_conditions = True
    conditioning_inputs = ("image", "preferences", "expert_ids")

    def __init__(
        self,
        base_channels: int = 16,
        preference_dim: int = 7,
        expert_count: int = 5,
        condition_dim: int = 64,
        segformer_model_name: str = DEFAULT_SEGFORMER_ENCODER,
        encoder_trainable: str = "frozen",
    ) -> None:
        super().__init__()
        b = int(base_channels)
        self.base_channels = b
        self.preference_dim = int(preference_dim)
        self.expert_count = int(expert_count)
        self.condition_dim = int(condition_dim)
        self.segformer_model_name = str(segformer_model_name)

        # --- hierarchical image encoder (no ADE20k decode head) -----------------
        self.encoder = _load_encoder(self.segformer_model_name)
        hidden_sizes = [int(value) for value in self.encoder.config.hidden_sizes]
        if len(hidden_sizes) != 4:
            raise ValueError(
                "Expected four SegFormer stages, got "
                f"{len(hidden_sizes)} from {self.segformer_model_name}"
            )
        self.encoder_hidden_sizes = tuple(hidden_sizes)

        # ImageNet statistics the pretrained weights expect. Applied to a copy of the
        # input inside the model only; the reconstruction target and the dataset's
        # colour representation are untouched.
        self.register_buffer(
            "segformer_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "segformer_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

        # Decoder widths, widest at the bottleneck: 8b, 8b, 4b, 2b for stages 4..1.
        c4, c3, c2, c1 = (b * 8, b * 8, b * 4, b * 2)
        self.decoder_channels = (c4, c3, c2, c1)

        # --- conditioning (M3 structure) ---------------------------------------
        self.preference_encoder = nn.Sequential(
            nn.Linear(self.preference_dim, self.condition_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.condition_dim, self.condition_dim),
        )
        self.expert_embedding = nn.Embedding(self.expert_count, self.condition_dim)
        self.condition_projection = nn.Sequential(
            nn.Linear(self.condition_dim * 2, self.condition_dim),
            nn.ReLU(inplace=True),
        )

        # --- decoder ------------------------------------------------------------
        h1, h2, h3, h4 = hidden_sizes
        self.proj4 = nn.Conv2d(h4, c4, 1)
        self.proj3 = nn.Conv2d(h3, c3, 1)
        self.proj2 = nn.Conv2d(h2, c2, 1)
        self.proj1 = nn.Conv2d(h1, c1, 1)

        self.bottleneck = DoubleConv(c4, c4)
        self.up3 = nn.Conv2d(c4, c3, 3, padding=1)
        self.fuse3 = DoubleConv(c3 * 2, c3)
        self.up2 = nn.Conv2d(c3, c2, 3, padding=1)
        self.fuse2 = DoubleConv(c2 * 2, c2)
        self.up1 = nn.Conv2d(c2, c1, 3, padding=1)
        self.fuse1 = DoubleConv(c1 * 2, c1)

        self.refine_mid = DoubleConv(c1, c1)
        self.refine_full = DoubleConv(c1, c1)
        self.output_conv = nn.Conv2d(c1, 3, 1)

        self.film_bottleneck = FiLM(c4, self.condition_dim)
        self.film3 = FiLM(c3, self.condition_dim)
        self.film2 = FiLM(c2, self.condition_dim)
        self.film1 = FiLM(c1, self.condition_dim)

        self.configure_encoder(encoder_trainable)

    # ------------------------------------------------------------------
    # Encoder trainability
    # ------------------------------------------------------------------

    def configure_encoder(self, mode: str) -> None:
        """Freeze / partially unfreeze / unfreeze the transformer encoder.

        ``frozen``  - every encoder parameter is frozen (default; fastest, smallest
                      optimiser state, deterministic features).
        ``partial`` - the two later stages are trainable, the first two stay frozen.
        ``full``    - every encoder parameter is trainable.
        """

        mode = str(mode).lower()
        if mode not in ENCODER_TRAINABILITY_MODES:
            raise ValueError(
                f"encoder_trainable must be one of {ENCODER_TRAINABILITY_MODES}, got {mode!r}"
            )

        self.encoder_trainable = mode
        self._trainable_encoder = mode != "frozen"

        if mode == "full":
            self.encoder.requires_grad_(True)
        else:
            self.encoder.requires_grad_(False)
            if mode == "partial":
                stages = _encoder_stage_modules(self.encoder)
                if len(stages) < 4:
                    raise ValueError(
                        "Cannot apply encoder_trainable='partial': unrecognised "
                        "SegFormer module layout."
                    )
                # The paired 4.x layout lists (patch_embedding, block) per stage.
                later = stages[-4:] if len(stages) == 8 else stages[2:]
                for module in later:
                    module.requires_grad_(True)

        # Frozen weights never see gradients, so keep them out of eval-mode dropout.
        self.encoder.train(self._trainable_encoder)

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.train(mode and self._trainable_encoder)
        return self

    def encoder_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.encoder.parameters() if p.requires_grad]

    def head_parameters(self) -> list[nn.Parameter]:
        encoder_ids = {id(p) for p in self.encoder.parameters()}
        return [
            p for p in self.parameters() if p.requires_grad and id(p) not in encoder_ids
        ]

    def parameter_groups(
        self,
        encoder_lr: float,
        decoder_lr: float,
        weight_decay: float,
    ) -> list[dict]:
        """Optimiser parameter groups with a separate (smaller) encoder LR.

        Returns only non-empty groups, so ``frozen`` mode yields a single group and the
        trainer's scheduler keeps reporting the decoder learning rate.
        """

        groups: list[dict] = []
        encoder_params = self.encoder_parameters()
        if encoder_params:
            groups.append(
                {"params": encoder_params, "lr": float(encoder_lr), "name": "encoder"}
            )
        head = self.head_parameters()
        if head:
            groups.append(
                {
                    "params": head,
                    "lr": float(decoder_lr),
                    "weight_decay": float(weight_decay),
                    "name": "decoder",
                }
            )
        return groups

    @property
    def architecture_kwargs(self) -> dict:
        """Constructor keywords needed to rebuild this model (checkpoint/package metadata)."""

        return {
            "base_channels": int(self.base_channels),
            "preference_dim": int(self.preference_dim),
            "expert_count": int(self.expert_count),
            "condition_dim": int(self.condition_dim),
            "segformer_model_name": str(self.segformer_model_name),
            "encoder_trainable": str(self.encoder_trainable),
        }

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def encode(self, image: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return the four hierarchical feature maps ``[B, C_i, H_i, W_i]``."""

        pixel_values = (image - self.segformer_mean) / self.segformer_std
        if self._trainable_encoder:
            output = self.encoder(pixel_values=pixel_values, output_hidden_states=True)
        else:
            with torch.no_grad():
                output = self.encoder(pixel_values=pixel_values, output_hidden_states=True)
        hidden_states = output.hidden_states
        if hidden_states is None or len(hidden_states) != 4:
            raise RuntimeError(
                "SegFormer returned no hierarchical hidden states; "
                f"got {None if hidden_states is None else len(hidden_states)}"
            )
        return tuple(hidden_states)

    @staticmethod
    def _upsample(tensor: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        return F.interpolate(
            tensor, size=reference.shape[-2:], mode="bilinear", align_corners=False
        )

    def _condition(self, preferences: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
        return self.condition_projection(
            torch.cat(
                [self.preference_encoder(preferences), self.expert_embedding(expert_ids)],
                dim=1,
            )
        )

    def _decode(
        self, hidden: tuple[torch.Tensor, ...], condition: torch.Tensor
    ) -> torch.Tensor:
        s1, s2, s3, s4 = hidden

        d4 = self.film_bottleneck(self.bottleneck(self.proj4(s4)), condition)
        d3 = self.film3(
            self.fuse3(torch.cat([self._upsample(self.up3(d4), s3), self.proj3(s3)], dim=1)),
            condition,
        )
        d2 = self.film2(
            self.fuse2(torch.cat([self._upsample(self.up2(d3), s2), self.proj2(s2)], dim=1)),
            condition,
        )
        d1 = self.film1(
            self.fuse1(torch.cat([self._upsample(self.up1(d2), s1), self.proj1(s1)], dim=1)),
            condition,
        )

        up = F.interpolate(d1, scale_factor=2, mode="bilinear", align_corners=False)
        up = self.refine_mid(up)
        up = F.interpolate(up, scale_factor=2, mode="bilinear", align_corners=False)
        up = self.refine_full(up)
        return torch.sigmoid(self.output_conv(up))

    def forward(
        self,
        image: torch.Tensor,
        preferences: torch.Tensor,
        expert_ids: torch.Tensor,
    ) -> torch.Tensor:
        condition = self._condition(preferences, expert_ids)
        prediction = self._decode(self.encode(image), condition)
        if prediction.shape[-2:] != image.shape[-2:]:
            prediction = F.interpolate(
                prediction, size=image.shape[-2:], mode="bilinear", align_corners=False
            )
        return prediction


__all__ = [
    "DEFAULT_SEGFORMER_ENCODER",
    "ENCODER_TRAINABILITY_MODES",
    "SegformerUNetConditioned",
]
