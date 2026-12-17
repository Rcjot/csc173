# M7.1 — SegFormer encoder + conditioned decoder with a high-resolution detail skip

**Registry name:** `segformer_unet_detail_conditioned`
**Module:** `src/colorengarde/models/segformer_unet_detail.py`
**Config:** `conf/train_segformer_unet_detail.yaml`
**Notebook:** `notebooks/data_exploration/10.1_segformer_unet_detail.ipynb`
**Tests:** `tests/test_segformer_unet_detail.py`

## Why

M7's finest SegFormer feature map is `H/4` — 64×64 for a 256×256 crop. The decoder has a
`H/4 → H/2 → H` upsample path, but no tensor in that path ever saw the image at full
resolution. Fine texture, edges and small structures therefore have to be re-synthesised
from coarse features. M7.1 adds the missing high-resolution pathway.

## What changed

M7.1 is `SegformerUNetConditioned` plus a detail branch; M7 is untouched.

```
image [B,3,H,W]
  ├─ SegFormer (frozen) ─► 4 stages ─► M7 stage fusion ─► d1 at H/4, 32 ch
  └─ detail_half : AvgPool2d(2) + DoubleConv(3, 8) ─► [B, 8, H/2, W/2]
     detail_full : DoubleConv(3, 8) at native resolution ─► [B, 8, H, W]

d1 ─► bilinear to H/2 ─► concat detail_half ─► refine_mid  (DoubleConv 40→32)
   ─► bilinear to H   ─► concat detail_full ─► refine_full (DoubleConv 40→32)
   ─► 1×1 conv ─► sigmoid ─► [B,3,H,W]
```

- **Fusion sites:** `refine_mid` (input `H/2`, 32+8 channels) and `refine_full`
  (input `H`, 32+8 channels). Both are the modules M7 already used for its final two
  upsample steps, widened rather than duplicated, so there are no dead parameters.
- The decoder is resized to *each detail map's own size* rather than by a fixed 2×
  factor, so fusion shapes stay correct for crops that are not multiples of 32.
- **Conditioning:** identical to M7 — the same preference MLP, expert embedding and the
  same four FiLM modules (`film_bottleneck`, `film3`, `film2`, `film1`). No FiLM is
  added for the detail stages, and the detail branch is unconditioned, so this run
  isolates the spatial pathway rather than mixing in a new conditioning route.
- **Encoder:** frozen, exactly as M7. Partial/full fine-tuning is a separate experiment.
- **Loss, data, split, crops, seed, optimizer, schedule, checkpoint rule:** unchanged.

## Parameters (base_channels=16, frozen encoder)

| | Parameters |
| --- | ---: |
| Frozen SegFormer-B0 | 3,319,392 |
| Trainable (M7.1) | 1,294,611 |
| Trainable (M7) | 1,288,355 |
| Detail pathway delta | **+6,256** (+0.49 % of M7's trainable budget) |

The delta is the two detail double-convs plus the widened first conv of the two refine
blocks. Memory overhead is small but not nil: the `H`-resolution refine block now takes
40 input channels instead of 32, and two extra 8-channel maps exist at `8×256×256`
per batch item. Batch 4 at 256 px remains the intended configuration.

## How to run

```
FIVEK_CONFIG_PATH=conf/train_segformer_unet_detail.yaml \
python -c "..."   # or open Notebook 10.1 and run it
```

The notebook is a thin driver over `FiveKTrainer`, identical to Notebook 10 except for
the architecture and the added detail checks. It writes to
`outputs/experiments/notebook10_1_segformer_unet_detail/` and saves
`outputs/checkpoints/best_segformer_unet_detail_package.pt`.

## Package / inference

The package records `architecture_name`, `detail_channels`, `segformer_model_name` and
`encoder_trainable`, so `load_model_package` and `ColorGrader` rebuild the exact module
graph. The Gradio app loads it through `--segformer-unet-checkpoint` (labelled
"SegFormer U-Net"; same `(X, P, E)` contract as M7, with sliders and expert selector
live). M7 and M7.1 packages are not interchangeable — different detail modules and
refine-block shapes — but both load through the same code path.

## What this experiment can and cannot show

- It answers one question: does adding a pixel-resolution detail pathway reduce masked
  L1 versus M7 on this subset, split and schedule.
- Masked L1 is a pixel metric. A small numeric gain does not prove perceptual sharpness;
  check the preview panel and per-expert table. The project's single-seed noise floor is
  roughly 0.003 masked L1.
- It cannot attribute any change to the *encoder* (frozen and identical to M7), and it
  says nothing about full-resolution inference.

**Adoption rule:** adopt M7.1 only if it improves validation masked L1 and is not worse
on the held-out test split than M7.
