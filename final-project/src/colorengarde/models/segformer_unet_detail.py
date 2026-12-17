"""M7.1: SegFormer-B0 encoder + conditioned decoder with a high-resolution detail path.

M7 reconstructs from SegFormer features whose finest map is ``H/4`` (64×64 for a 256×256
crop). Those features are strong semantically but coarse spatially, so fine texture and
edges have to be re-synthesised by the decoder. M7.1 adds the missing high-resolution
pathway: two lightweight convolutional detail maps computed **directly from the RGB
input**, fused into the decoder at ``H/2`` and ``H``.

Everything else is M7, unchanged and inherited:

- the same pretrained SegFormer-B0 encoder, frozen by default;
- the same four hierarchical feature maps, projections and stage-3/2/1 fusion;
- the same preference MLP + expert embedding + FiLM set at exactly the same stages
  (``film_bottleneck``, ``film3``, ``film2``, ``film1``). No FiLM is added for the
  detail stages, so the only difference from M7 is the detail pathway itself;
- the same masked-L1 objective and training protocol.

Shape trace for a ``256 x 256`` crop::

    image  [B,3,256,256]
      ├─ SegFormer ─► 64,32,16,8 px features ─► decoder ─► 64 px (32 ch)
      └─ detail_half  [B, wd, 128,128]   (avg-pool 2x + double conv)
         detail_full  [B, wd, 256,256]   (double conv on the full-resolution image)

    decoder 64 px ─► up to 128, concat detail_half, double conv
                  ─► up to 256, concat detail_full, double conv
                  ─► 1x1 conv ─► sigmoid ─► [B,3,256,256]

The detail branch is deliberately **unconditioned**: it sees only pixels, so a measured
difference against M7 is attributable to the added spatial information rather than to a
new conditioning route.
"""

from __future__ import annotations

import torch

import torch.nn as nn
import torch.nn.functional as F

from .segformer_unet import DEFAULT_SEGFORMER_ENCODER, SegformerUNetConditioned
from .unet import DoubleConv


class SegformerUNetDetailConditioned(SegformerUNetConditioned):
    """M7 plus a high-resolution convolutional detail skip, ``f(X, P, E)``.

    The detail pathway is two small convolutional stacks on the RGB input, one at half
    resolution and one at full resolution. They are concatenated into the two final
    decoder stages, which are widened accordingly (``refine_mid`` / ``refine_full`` keep
    their names but accept ``decoder_channels[-1] + detail_channels`` inputs).

    No conditioning is applied to the detail features and no new FiLM stage is added;
    the conditioning mechanism is exactly M7's.
    """

    architecture_name = "segformer_unet_detail_conditioned"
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
        detail_channels: int = 8,
    ) -> None:
        super().__init__(
            base_channels=base_channels,
            preference_dim=preference_dim,
            expert_count=expert_count,
            condition_dim=condition_dim,
            segformer_model_name=segformer_model_name,
            encoder_trainable=encoder_trainable,
        )

        wd = int(detail_channels)
        if wd <= 0:
            raise ValueError(f"detail_channels must be positive, got {detail_channels!r}")
        self.detail_channels = wd
        c1 = self.decoder_channels[-1]

        # Detail pathway: pixels only, no conditioning. The half-resolution map averages
        # the image first (a cheap, alias-free downsample) and the full-resolution map is
        # convolved at native resolution so edges and texture are preserved.
        self.detail_half = nn.Sequential(
            nn.AvgPool2d(kernel_size=2, ceil_mode=True),
            DoubleConv(3, wd),
        )
        self.detail_full = DoubleConv(3, wd)

        # Widen the two final fusion stages to accept the detail maps. Same attribute
        # names as M7 so the decoder reads identically; there are no dead modules.
        self.refine_mid = DoubleConv(c1 + wd, c1)
        self.refine_full = DoubleConv(c1 + wd, c1)

    @property
    def architecture_kwargs(self) -> dict:
        kwargs = dict(super().architecture_kwargs)
        kwargs["detail_channels"] = int(self.detail_channels)
        return kwargs

    @staticmethod
    def _resize_to(tensor: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        return F.interpolate(
            tensor, size=reference.shape[-2:], mode="bilinear", align_corners=False
        )

    def _decode(
        self, hidden: tuple[torch.Tensor, ...], condition: torch.Tensor
    ) -> torch.Tensor:
        """Return the ``H/4`` decoder features (stage fusion only).

        The block below mirrors :meth:`SegformerUNetConditioned._decode`'s stage fusion,
        so M7's implementation stays untouched; M7.1's detail fusion happens in
        :meth:`forward`, where the original image is still available.
        """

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
        return self.film1(
            self.fuse1(torch.cat([self._upsample(self.up1(d2), s1), self.proj1(s1)], dim=1)),
            condition,
        )

    def forward(
        self,
        image: torch.Tensor,
        preferences: torch.Tensor,
        expert_ids: torch.Tensor,
    ) -> torch.Tensor:
        condition = self._condition(preferences, expert_ids)
        d1 = self._decode(self.encode(image), condition)

        detail_half = self.detail_half(image)
        detail_full = self.detail_full(image)

        # Resize to each detail map's own size rather than a fixed 2x factor, so the
        # fusion shapes stay correct for crops that are not multiples of 32.
        up = self._resize_to(d1, detail_half)
        up = self.refine_mid(torch.cat([up, detail_half], dim=1))
        up = self._resize_to(up, detail_full)
        up = self.refine_full(torch.cat([up, detail_full], dim=1))

        prediction = torch.sigmoid(self.output_conv(up))
        if prediction.shape[-2:] != image.shape[-2:]:
            prediction = F.interpolate(
                prediction, size=image.shape[-2:], mode="bilinear", align_corners=False
            )
        return prediction


__all__ = ["SegformerUNetDetailConditioned"]
