# M7 — SegFormer-B0 encoder + conditioned U-Net decoder

**Registry name:** `segformer_unet_conditioned`
**Module:** `src/colorengarde/models/segformer_unet.py`
**Config:** `conf/train_segformer_unet.yaml`
**Notebook:** `notebooks/data_exploration/10_segformer_encoder_unet_decoder.ipynb`
**Tests:** `tests/test_segformer_unet_conditioned.py`

## What this experiment is

A preference- and expert-conditioned renderer `Ŷ = f(X, P, E)` in which **all image
features come from a pretrained hierarchical transformer encoder** and a **new
convolutional decoder** reconstructs the RGB output. The seven Develop preferences,
the five expert identities, the loss, the split and the schedule are unchanged from
M3.

## How it differs from M4/M5/M6

| | M3 `conditioned_unet_film` | M4/M5/M6 semantic-prior variants | **M7 `segformer_unet_conditioned`** |
| --- | --- | --- | --- |
| Image encoder | convolutional U-Net (`enc1..enc4`, `bottleneck`) | same convolutional U-Net | **SegFormer-B0 stages 1–4** (no `enc1..enc4`) |
| Role of SegFormer | — | frozen ADE20k **class-probability prior**, projected and fused into encoder stage 1 only | **the encoder itself**; its four hidden states drive the whole decoder |
| SegFormer output used | — | `softmax(logits)` at 512×512, resized back to the crop | the four hierarchical feature maps, **no decode head is instantiated** |
| Decoder | transposed conv + skip concat | unchanged from M3 | new projections + bilinear upsample + fusion double-convs + two refine blocks |
| Conditioning | FiLM in encoder and decoder | unchanged | FiLM at the bottleneck and at every decoder fusion output |
| Encoder trainability | trainable (by design) | frozen | configurable: `frozen` (default), `partial`, `full` |

M4/M5/M6 answer "does a pretrained semantic prior add signal to a convolutional
backbone?" M7 answers a different question: "is transformer feature extraction a better
image representation for this task than a small convolutional encoder, when the decoder
is convolutional and spatial?" Reusing the old first-stage-only fusion would have
answered neither, which is why the convolutional encoder is removed rather than
augmented.

## Architecture

```
image X [B,3,256,256]
  │  ImageNet normalize (buffers: segformer_mean / segformer_std)
  ▼
SegformerModel (pretrained, decode head never built)
  stage 1 [B, 32, 64, 64]   stage 2 [B, 64, 32, 32]
  stage 3 [B,160, 16, 16]   stage 4 [B,256,  8,  8]
  │
  │  proj1..proj4 (1×1 conv → 2b / 4b / 8b / 8b)
  ▼
bottleneck DoubleConv(8b) ── FiLM(c) ──► up 3×3 → concat proj3 → fuse3 ── FiLM(c)
                                      ──► up 3×3 → concat proj2 → fuse2 ── FiLM(c)
                                      ──► up 3×3 → concat proj1 → fuse1 ── FiLM(c)
                                      ──► 2× bilinear → refine_mid → 2× bilinear → refine_full
                                      ──► 1×1 conv → 3 channels → sigmoid
```

At `base_channels=16` the decoder widths are `(128, 128, 64, 32)` for stages 4→1, so
the widest tensors live at 8×8 and every 256×256 convolution runs at 32 channels.

Conditioning is the M3 mechanism, reusing `colorengarde.models.unet.FiLM` and the same
`preference_encoder → condition_projection ← expert_embedding` fusion:

```
c = MLP([preference_MLP(P) ; expert_embedding(E)])          # [B, condition_dim]
F' = F * (1 + gamma(c)) + beta(c)                            # at five decoder stages
```

### Preprocessing boundary

The ImageNet normalization is applied **inside** `encode()`, to a copy of the input, and
only for the backbone. The reconstruction pathway, the dataset's colour representation,
the target tensors and the masked-L1 denominator are untouched. No resize to 512 is
performed: the backbone runs at the crop resolution, and the decoder output is
interpolated to the exact input size if the crop is not a multiple of 32.

### Encoder trainability

| Mode | Effect | Optimiser groups |
| --- | --- | --- |
| `frozen` (default) | every encoder parameter frozen; backbone forced to `eval()` so block dropout cannot make features non-deterministic | decoder only — one group |
| `partial` | first two stages frozen, last two trainable | `encoder` @ `encoder_learning_rate`, `decoder` @ `learning_rate` |
| `full` | whole backbone trainable | same two groups |

The ADE20k decode head is never constructed, so it cannot enter the optimiser or the
state dict. `torch.autocast` (AMP) wraps the transformer as usual; the frozen forward
runs under `torch.no_grad()`.

## Parameter counts (base_channels=16, frozen encoder)

| Quantity | Parameters |
| --- | ---: |
| Frozen SegFormer-B0 encoder | 3,319,392 |
| Trainable decoder + conditioning | 1,288,355 |
| Total in checkpoint | 4,607,747 |
| M3 comparison (`ConditionedUNet`) | 2,041,139 trainable |

The trainable budget is smaller than M3's, but the *trainable decoder alone* is larger
than M3's entire decoder chain; the difference is that M3 also trains a convolutional
encoder while M7 gets its encoder for free (pretrained, frozen). Runs with
`encoder_trainable: full` use a separate 1e-5 LR group for the backbone.

## Package / inference contract

A saved package carries `architecture_name`, `base_channels`, `preference_dim`,
`expert_count`, `condition_dim`, `segformer_model_name`, `encoder_trainable`,
preference order, expert mapping and normalization statistics. `load_model_package`
rebuilds the module (including the backbone structure) and loads the state dict, so
`ColorGrader` and the Gradio app work without notebook state. The Gradio app exposes the
model under `--segformer-unet-checkpoint`, labelled "SegFormer U-Net", with sliders and
the expert selector live.

Checkpoints written by `FiveKTrainer` additionally record the model's
`architecture_kwargs`, so a bare `best_checkpoint.pt` names its backbone and mode even
without the package file. Checkpoints from this architecture are **not** interchangeable
with M3/M4/M6 checkpoints (different keys, different shapes).

## Known limitations

- The encoder was pretrained on ADE20k segmentation, not on photographic grading; its
  features may or may not be useful here. That is the experiment.
- A frozen encoder cannot adapt to the FiveK domain. `encoder_trainable: partial/full`
  is supported, but a fully fine-tuned run is a different experiment and is much more
  expensive on 8 GB VRAM.
- `SegformerModel.from_pretrained` prints a short load report listing the unused
  ADE20k `decode_head.*` keys. That is expected and confirms the head was excluded.
- The model reconstructs the backbone from `segformer_model_name`, so an offline run
  needs the Hugging Face cache populated before `HF_HUB_OFFLINE=1`.
- Results must be reported against M3 under the same split and schedule. Do not assume
  M7 wins.
