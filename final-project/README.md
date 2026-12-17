# Color En Garde: Preference- and Expert-Conditioned Photo Enhancement

**CSC173 Deep Computer Vision — Final Project**  
_Mindanao State University – Iligan Institute of Technology_  
**Student:** Joshua Ray D. Haganas, 2023-0058
**Semester:** AY 2025–2026, 1st Semester

[![Python](https://img.shields.io/badge/Python-3.11+-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1-orange)](https://pytorch.org)
[![Gradio](https://img.shields.io/badge/Demo-Gradio-ff7c00)](https://gradio.app)
[![Tests](https://img.shields.io/badge/tests-87%20passing-brightgreen)](tests)
[![Dataset](https://img.shields.io/badge/Dataset-MIT%20Adobe%20FiveK-6b6b6b)](https://data.csail.mit.edu/graphics/fivek/)

## Abstract

Colour grading is normally done by hand, and the result depends both on the scene and on the
editor's taste. This project asks whether a convolutional image-to-image network can learn
FiveK's expert retouching as a _conditioned_ transformation: given a photograph, seven
numerical Lightroom Develop values, and one of the five expert identities (A–E), produce the
rendition that expert would have produced. The system is `Ŷ = fθ(X, P, E)`, a compact U-Net
whose preference MLP and expert embedding are injected through FiLM modulation at five
feature stages. Data comes from the MIT-Adobe FiveK catalog: 25,000 expert renditions were
audited at the record level (24,188 carry all seven Develop values), and 200 source
photographs with their 1,000 renditions were rendered, ICC-converted, alignment-checked and
split by source into 614 / 158 / 194 pairs. On the 40 held-out source photographs the best
model reaches **masked L1 0.0850 and 20.05 dB PSNR**, against **0.1128 / 17.85 dB** for an
image-only U-Net trained on the identical records — but a frozen ADE20k semantic prior _hurt_
both conditioned and expert-only models, and a held-out sensitivity probe shows the seven
Develop sliders move the output by less than one 8-bit level per standard deviation. The
honest contribution is a reproducible conditioned pipeline, a seven-model ablation ladder, and
two documented negative results.

## Table of Contents

- [Introduction](#introduction)
- [Related Work](#related-work)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation](#installation)
- [Reproducing the results](#reproducing-the-results)
- [References](#references)

## Introduction

### Problem Statement

Applying one fixed preset to every photograph fails, because the same edit has different
consequences in a sky, a face and a shadowed wall. Professional retouchers solve this by
reading the image and then moving global controls — exposure, contrast, white balance,
shadow lift, vibrance, saturation — by amounts that depend on both the scene and their own
style. Two questions follow, and this project treats them as measurable rather than assumed:

1. Can a network reproduce an expert's rendition of a photograph it has never seen?
2. Does telling the network _which_ controls were requested, and _which_ expert asked for
   them, actually improve the reconstruction — or does a plain U-Net learn just as much from
   image content alone?

Answering (2) requires an ablation ladder, not a single model, because five renditions of the
same photograph share one input; an unconditional network can score respectably by learning
the _average_ of the five targets. Every claim below is therefore paired with the baseline it
has to beat.

### Objectives

| #   | Objective                                                                                                                                     | Status                                                                  |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| 1   | Extract a documented seven-value Develop vector and expert identity per rendition from the FiveK Lightroom catalog                            | **Done** — record-level export for 25,000 renditions                    |
| 2   | Build a reproducible pair pipeline: deterministic RAW render, ICC-corrected targets, verified geometry, validity masks, source-grouped splits | **Done** — 1,000 renditions, 966 usable pairs, 198 sources              |
| 3   | Train a U-Net conditioned on `(X, P, E)` and evaluate it on held-out sources                                                                  | **Done** — M3, test masked L1 0.0918                                    |
| 4   | Test whether a pretrained semantic prior helps                                                                                                | **Done, negative** — M4 and M6 both worse than their non-semantic twins |
| 5   | Run the conditioning ablations: image-only, expert-only, preference+expert, semantic                                                          | **Done** — seven-rung ladder on identical splits                        |
| 6   | Package the model and ship a demo that takes a photo, seven sliders and an expert choice                                                      | **Done** — Gradio app, package loader, 87 passing tests                 |

![One source photograph and the five expert renditions the model is trained to reproduce (input render first)](docs/images/dataset_sample.png)

## Related Work

- **MIT-Adobe FiveK** [1] released 5,000 photographs, each retouched by five professional
  experts, together with the Lightroom catalog used here. The dataset is the standard
  benchmark for supervised photo enhancement, but it was published for _global tonal
  adjustment_; the per-rendition Develop settings we condition on have to be recovered from
  the catalog and XMP rather than read off a label file.
- **U-Net** [2] remains the default encoder–decoder for paired image-to-image work at this
  data scale: four downsampling stages, skip concatenations, a small parameter budget.
- **FiLM** [3] showed that per-channel affine modulation `F ↦ F(1+γ)+β`, predicted from a
  side input, conditions a convolutional trunk far more cheaply than concatenating the
  condition into every layer. That is the mechanism used here for both the preference vector
  and the expert identity.
- **HDRNet** [4] learns a bilateral grid of local affine colour transforms from a
  downsampled image and a learned feature map — the strongest argument that photo enhancement
  is a _spatially varying_ function, which is why our decoder predicts a full-resolution RGB
  image rather than a small set of global coefficients.
- **Deep Photo Enhancer** [5] demonstrated unpaired GAN enhancement; we stay supervised,
  because FiveK gives exact input/target pairs and pixel correspondence is the point of the
  conditioning study.
- **SegFormer** [6] supplies the hierarchical transformer encoder and the frozen ADE20k
  segmentation prior used in the two failed semantic variants.

**Gap.** FiveK conditioning work usually conditions on the _target expert only_, or on a
learned style code. This project conditions on the **explicit numeric Develop vector recorded
in the catalog** _and_ the expert identity, and reports the ablation ladder needed to say
whether either input earns its place. The semantic-prior experiment tests a second, separate
hypothesis — that scene structure helps — with matched controls rather than a new architecture
alone.

## Methodology

### Dataset

Two sources with different jobs: the **utility-managed image download** (DNGs + expert 16-bit
TIFFs) and the **original Lightroom catalog** `fivek.lrcat`, opened read-only for its Develop
metadata. Expert identity is resolved through A–E _collection membership_, never from the
`copyName` of a virtual copy.

The table is the actual data funnel; every experiment below runs on the last row.

| Stage                                                    |             Records |           Sources | Note                                              |
| -------------------------------------------------------- | ------------------: | ----------------: | ------------------------------------------------- |
| Catalog records in the A–E expert collections            |              25,000 |             5,000 | 5,000 renditions per expert                       |
| Renditions with exactly one `crs:HasSettings=True` block |              24,204 |                 — | A 4,276 · B 5,000 · C 5,000 · D 4,928 · E 5,000   |
| …with all seven Develop values numeric and finite        |              24,188 |                 — | 16 more records fail the seven-value check only   |
| Renditions whose DNG + TIFF were actually downloaded     |               1,000 |               200 | the “available subset” used here                  |
| …and eligible for conditioned training                   |                 970 |                 — | missing values are excluded, never zero-filled    |
| …and preprocessed successfully                           |                 966 |               198 | 4 records / 2 sources dropped by the pair checker |
| **Train / Validation / Test**                            | **614 / 158 / 194** | **126 / 32 / 40** | split by _source_, all five renditions together   |

The **seven controls**, in this fixed order, are absolute Lightroom Develop values, not deltas
relative to the rawpy render: `pref_exposure`, `pref_contrast`, `pref_temperature`,
`pref_tint`, `pref_shadows`, `pref_vibrance`, `pref_saturation`. Normalisation statistics are
fitted on training sources only and stored in every checkpoint package.

**Preprocessing** (one contract for every sample, recorded in the manifest):

| Step              | What is done                                                                                                         | Why it matters                                                      |
| ----------------- | -------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| RAW render        | rawpy: AHD demosaic, camera white balance, no auto-brightness, gamma (1,1), 16-bit sRGB, flip disabled               | one deterministic `X` per source, reused for all five experts       |
| Target conversion | expert TIFF read with `tifffile`, converted through its embedded **ROMM/ProPhoto ICC profile** to sRGB (LittleCMS 2) | a TIFF is not sRGB just because a library opens it                  |
| Geometry          | SIFT + RANSAC check per pair; centre-crop to the common frame; validity mask marks pixels outside the target's frame | the input and target must occupy the same pixel grid                |
| Storage           | 16-bit TIFF, longest side ≤ 1024 px                                                                                  | full-resolution storage extrapolates to ≈1.46 TiB for 5,000 sources |
| Training tensors  | synchronised crops — random 256² (or 512²) for training, deterministic centre crop for validation and test           | input, target and mask are never cropped independently              |

Pilot diagnostics: 45/45 pairs `STRONG_MATCH`, median reprojection error 0.33 px. Across the
1,000-rendition subset the stored masks keep a mean 98.9 % of pixels valid (min 83.1 %). That
verifies correspondence; it does **not** prove perfect registration, which is why the mask is
carried into the loss.

### Architecture

![Pipeline and conditioned U-Net](docs/images/architecture.png)

The condition path is deliberately small. The seven normalised values go through a
`7→64→64` MLP, the expert ID through `nn.Embedding(5, 64)`, and the two are concatenated and
projected back to 64 dimensions:

$$
c = W_c\,\big[\,\mathrm{MLP}(P) \; ; \; \mathrm{Emb}(E)\,\big], \qquad
F' = F \odot \big(1 + \gamma(c)\big) + \beta(c)
$$

where `γ, β` are predicted from `c` by a `64 → 64 → 2C` MLP and `F` is a feature map of width `C`. FiLM is applied to
all four encoder stages and to the bottleneck, so both conditions can rescale features at
every resolution. Output is a `1×1` convolution to 3 channels followed by a sigmoid, in the
same sRGB `[0,1]` representation as the target.

### Additional architectures: semantic prior and detail pathway

**M4 — semantic-prior U-Net.** M4 keeps M3’s convolutional U-Net and its `(X, P, E)` FiLM conditioning. A frozen ADE20K-pretrained SegFormer-B0 processes a resized copy of the input; its class-probability maps are projected and fused with the first U-Net encoder stage. It is an auxiliary semantic feature branch, not a replacement encoder. In this experiment, the semantic prior did not improve held-out results over M3.

![M4 architecture: M3 convolutional U-Net with frozen SegFormer semantic prior fused at encoder stage 1](docs/images/architecture_m4.png)

**M7.1 — SegFormer U-Net with detail skips.** M7.1 replaces M3’s convolutional encoder with a frozen hierarchical SegFormer-B0 encoder and uses a conditioned convolutional decoder. Since SegFormer’s finest feature map is at H/4, two unconditioned convolutional paths from the RGB input add detail at H/2 and full resolution. Develop values and expert identity still condition the decoder through FiLM. M7.1 achieved the best test masked L1 in the reported ladder; its detail pathway also addresses the softer outputs seen in M7.

![M7.1 architecture: SegFormer encoder, FiLM-conditioned decoder, and half-/full-resolution detail paths](docs/images/architecture_m7_1.png)

Seven models were trained, all on the same 614 / 158 / 194 records, crops, seed and schedule:

| ID   | Registry name                       | Inputs    |                                                                 What changes | Trainable params |
| ---- | ----------------------------------- | --------- | ---------------------------------------------------------------------------: | ---------------: |
| M0   | `image_only_unet`                   | `X`       |                                               plain U-Net, no condition path |        1,942,611 |
| M1   | `expert_conditioned_unet`           | `X, E`    |                              expert embedding → global affine on the _input_ |        1,942,969 |
| M3   | `conditioned_unet_film`             | `X, P, E` |                  MLP + embedding → FiLM (the model of record for the design) |        2,041,139 |
| M4   | `semantic_conditioned_unet`         | `X, P, E` |               M3 + frozen ADE20k SegFormer-B0 prior fused at encoder stage 1 |        2,044,131 |
| M6   | `expert_semantic_conditioned_unet`  | `X, E`    |                                                   M1 + the same frozen prior |        1,945,961 |
| M7   | `segformer_unet_conditioned`        | `X, P, E` | SegFormer-B0 **encoder** replaces the conv encoder; conditioned conv decoder |        1,288,355 |
| M7.1 | `segformer_unet_detail_conditioned` | `X, P, E` |                        M7 + unconditioned detail maps fused at `H/2` and `H` |        1,294,611 |

M7/M7.1 carry a frozen 3,319,392-parameter backbone on top of their trainable decoder.
M1 places its expert bias on the input rather than on a feature map because every convolution
here is followed by GroupNorm, which cancels a constant offset added deeper in the network —
that mistake was tried first, measured as a ~1e-7 gradient, and rejected.

### Training Protocol

| Parameter      | Value                                                                                     |
| -------------- | ----------------------------------------------------------------------------------------- |
| Crop size      | 256 × 256 (M0–M7.1) · 512 × 512 (M7.1-detloss)                                            |
| Batch size     | 4                                                                                         |
| Base channels  | 16                                                                                        |
| Optimiser      | AdamW, lr 2e-4, weight decay 1e-5                                                         |
| Schedule       | up to 60 epochs, `ReduceLROnPlateau`, early stop patience 12                              |
| Precision      | AMP (autocast fp16) + gradient clipping at 1.0                                            |
| Loss           | masked L1 over pixels valid in both input and target                                      |
| Detail variant | masked L1 + 0.1 × (masked gradient L1 between prediction and target), forward differences |
| Selection      | best **validation** masked L1; test split read once, after training                       |
| Seed           | 42 (single seed per model)                                                                |

The detail term exists because pure L1 has a locally smooth optimum: M7 kept only 62 % of the
target's high-frequency energy while still beating the convolutional U-Net on L1. Comparing
image gradients makes lost structure directly expensive.

```python
# experiments are config-driven; hyperparameters are never hard-coded in notebooks
from colorengarde.training import FiveKTrainer, load_experiment_config
from colorengarde.models.registry import get_model_class

spec = load_experiment_config("conf/train_segformer_unet_detail.yaml")
model = get_model_class(spec.hyperparams.architecture)(
    base_channels=spec.hyperparams.base_channels
)

trainer = FiveKTrainer(
    model=model,
    optimizer=torch.optim.AdamW(model.parameters(), lr=spec.hyperparams.learning_rate),
    train_loader=train_loader,
    validation_loader=validation_loader,
    device="cuda",
    config=spec.hyperparams,
    experiment=spec.experiment,
)
metadata = trainer.fit()          # checkpoint selected on validation masked L1
```

## Experiments & Results

**Metrics.** _Masked L1_ is the mean absolute error over pixels valid in both images, on the
`[0,1]` representation; _masked PSNR_ is `10·log10(1/MSE)` from the same masked MSE, computed
over the whole split. _Detail L1_ is the same average over image gradients, and _detail
retained_ is the ratio of predicted to target gradient energy (100 % = as much structure as
the target). **All numbers are 194 held-out pairs from 40 source photographs that no model saw
during training; the dataset is a 200-source subset of FiveK, not the full 5,000.**

### The conditioning ladder (256 × 256 centre crops)

| Model                       | Inputs    |    Params | Best epoch | Test masked L1 ↓ |  Test PSNR ↑ |
| --------------------------- | --------- | --------: | ---------: | ---------------: | -----------: |
| M0 plain U-Net              | `X`       | 1,942,611 |         29 |          0.11279 |     17.85 dB |
| M4 FiLM + semantic          | `X, P, E` | 2,044,131 |         38 |          0.10087 |     18.43 dB |
| M6 expert + semantic        | `X, E`    | 1,945,961 |         40 |          0.09838 |     18.78 dB |
| M1 expert-only              | `X, E`    | 1,942,969 |         39 |          0.09637 |     18.98 dB |
| M3 FiLM                     | `X, P, E` | 2,041,139 |         38 |          0.09175 |     19.37 dB |
| M7 SegFormer encoder        | `X, P, E` | 1,288,355 |         50 |          0.08899 |     19.36 dB |
| **M7.1 SegFormer + detail** | `X, P, E` | 1,294,611 |         29 |     **0.084997** | **20.05 dB** |

Reading the ladder from the bottom up:

- **Conditioning earns its place, mostly through the expert ID.** Removing both conditions
  costs 0.0210 L1 (18.7 % relative, −1.52 dB). Knowing only _which expert_ recovers most of it
  (0.0164 of the 0.0210); the seven Develop values add the remaining 0.0046.
- **The semantic prior fails twice.** M4 is 0.0091 worse than M3 at +61 % epoch time, and worse
  on validation too (0.0908 vs 0.0855). M6 is 0.0020 worse than M1 at +52 % while its _validation_
  loss is lower (0.0832 vs 0.0889) — the prior learns something validation likes and held-out
  sources do not, which is the signature of fitting the extra channel rather than using it.
- **A transformer encoder helps only when the detail path is restored.** M7 improves L1 by
  3 % over M3 but loses structure (see below); M7.1 fixes that and beats every other model on
  both L1 and PSNR.

### Apples-to-apples: every package re-scored on identical 512² centre crops

Absolute L1 depends on the crop, so all five saved packages were re-scored on the same
512-pixel centre crops — the only fully fair comparison in this project.

| Package (trained at)           | Masked L1 ↓ | Detail L1 ↓ |        PSNR ↑ | Detail retained |
| ------------------------------ | ----------: | ----------: | ------------: | --------------: |
| M3 conv U-Net (256²)           |     0.07832 |     0.01557 | **21.479 dB** |         101.6 % |
| M4 semantic (256²)             |     0.08739 |     0.01545 |     20.565 dB |          98.9 % |
| M7 SegFormer (256²)            |     0.08178 |     0.01856 |     20.676 dB |      **62.3 %** |
| M7.1 SegFormer + detail (256²) | **0.07657** |     0.01400 |     21.467 dB |          89.3 % |
| M7.1 + detail loss (512²)      |     0.07896 | **0.01346** |     21.330 dB |      **91.0 %** |

This is the most informative table in the report: M7.1 has the lowest L1, M3 holds the highest
PSNR by 0.01 dB (a tie in practice), and the detail column separates the models sharply —
M7 retains barely three-fifths of the target's structure, which is exactly the “blurry” failure
the commit history noticed by eye. The 512² + gradient-loss run has the best detail fidelity
and 91 % retention, at +3.1 % relative L1 and −0.14 dB against M7.1. Crop size and the
gradient term changed together in that run, so it is not a clean two-factor attribution, and
0.0024 L1 is below this project's ~0.003 single-seed noise floor: **M7.1 and M7.1-detloss are
not distinguishable on L1 alone; they are distinguishable on retained detail.**

![Validation curves for the ladder, re-scored test L1 on identical 512² crops, and detail retention](docs/images/training_curves.png)

### Per-expert behaviour (test masked L1, 256² crops)

| Model | A (36) | B (40) | C (40) |     D (38) | E (40) |
| ----- | -----: | -----: | -----: | ---------: | -----: |
| M0    | 0.1041 | 0.1013 | 0.1010 |     0.1295 | 0.1280 |
| M1    | 0.0997 | 0.0906 | 0.0898 |     0.1096 | 0.0931 |
| M3    | 0.0882 | 0.0830 | 0.0884 |     0.1095 | 0.0901 |
| M7.1  | 0.0877 | 0.0759 | 0.0793 | **0.0960** | 0.0870 |

Expert D is hardest for every model and Expert B easiest — the same ordering for every run
in the project, which suggests it is a property of the renditions (D's edits deviate furthest
from the five-expert average, B's are closest), not of any particular architecture. Conditioning
narrows the spread (D−B is 0.028 for M0, 0.027 for M3, 0.020 for M7.1).

### Does the model actually _use_ its conditions?

A lower L1 says the model fits better; it does not say the conditions are connected. Swapping
conditions on the test split isolates that.

| Probe (M3, held-out split)                  | Δ masked L1 | Mean \|Δ output\| |
| ------------------------------------------- | ----------: | ----------------: |
| true conditions                             |           — |                 — |
| expert ID switched to another expert's      |    +0.00142 |   0.0124 (≈3/255) |
| preference vectors shuffled between samples |    +0.00027 | 0.0022 (≈0.6/255) |
| both wrong                                  |    +0.00160 |   0.0126 (≈3/255) |

Per-control sensitivity for a **+1 σ** move, holding the image and expert fixed:
exposure 0.00144, contrast 0.00042, temperature 0.00060, tint 0.00065, shadows 0.00042,
vibrance 0.00051, saturation 0.00088 — i.e. a one-standard-deviation slider move changes the
average pixel by **0.1–0.4 of one 8-bit level**. The expert path is ~10× more influential than
the slider path, and M1 (expert-only) responds to an expert swap _more_ strongly (0.0339,
≈8.6/255) than M3 does.

**This is the project's most important negative finding.** Sliders that barely move the output
cannot honestly be presented as controls, even though the metrics improve with conditioning.
The likely causes are (a) correlations between `P` and `E` in the training distribution let
the expert embedding absorb the signal, and (b) L1-trained regression attenuates inputs it
cannot resolve — an explicit condition drop-out / slider-randomisation schedule is the obvious
next experiment.

### Reference floors

To know whether 0.0850 is good, three trivial predictors were scored on the same pixels:

| Reference                                               | Mean masked L1 |
| ------------------------------------------------------- | -------------: |
| copy the input render (`X` itself)                      |        0.13370 |
| mean of the five expert targets of that source (oracle) |        0.05764 |
| median of the five expert targets (oracle, L1-optimal)  |        0.05351 |

The oracle rows are _not_ deployable — they use the test targets of the same photograph — but
they bound what an unconditional model can be asked to do. Every trained model is **above**
the oracle floor; the best (0.0850) is ~1.5× it. So the headroom is real, and the floors also
explain M0's respectable 0.1128: predicting the expert average is easy, and conditioning has
to beat it.

### Demo

![Held-out predictions from M7.1: input, prediction, expert-edited target, |error|×3](docs/images/test_predictions_m7_1.jpg)

The Gradio app takes one photograph, seven sliders and generates all five expert renditions
side by side, with a model selector across every package in this report (image-only and
expert-only modes disable the sliders, because those models do not consume them).

> **Video walkthrough:** the 5-minute demo is submitted with the course deliverables; it is not
> committed here (the repository carries code, figures and the artifacts map instead).

### Inference gallery

Six photographs the model never saw, run through the packaged `(X, P, E)` model
(`best_segformer_unet_detail_512_package.pt`) at one fixed preference vector each. Every row
holds the input and the seven sliders constant and varies **only the expert profile**, so a row
isolates $E$. The number under each tile is the mean absolute change from the input, in 8-bit
levels — there is no target here, so it measures how far a profile moved the image, not quality.

Generated by `scripts/make_inference_examples.py`; the presets are fixed in that file and every
sample is rendered, so nothing is cherry-picked.

| Preset | Exposure | Contrast | Temp (K) | Tint | Shadows | Vibrance | Saturation |
| ------------ | -------: | -------: | -------: | ---: | ------: | -------: | ---------: |
| `neutral`    |        0 |        0 |     5500 |    0 |       0 |        0 |          0 |
| `warm_punch` |    +0.25 |      +22 |     7200 |   +8 |     +18 |      +28 |         +9 |
| `moody_cool` |    −0.35 |      +30 |     4100 |   −6 |     −12 |       −8 |        −16 |

`neutral` is close to the training-set mean, so it asks for no slider change at all and the
row shows the expert path alone. The other two move every control, which is the request these
numbers actually test.

**Warm, punchy (`warm_punch`)**

![Cuban street: input then experts A–E under a warm, punchy preset](docs/images/inference/classic_car_cuba__warm_punch.jpg)

![Fruit market: input then experts A–E under a warm, punchy preset](docs/images/inference/colorful_fruit_market__warm_punch.jpg)

![Mountain lake at sunrise: input then experts A–E under a warm, punchy preset](docs/images/inference/mountain_sunrise__warm_punch.jpg)

**Cool, moody (`moody_cool`)**

![Neon street at night: input then experts A–E under a cool, moody preset](docs/images/inference/neon_city_night__moody_cool.jpg)

![Portrait under gel lights: input then experts A–E under a cool, moody preset](docs/images/inference/dramatic_portrait__moody_cool.jpg)

![Pastel Lisbon alley: input then experts A–E under a cool, moody preset](docs/images/inference/colorful_lisbon_street__moody_cool.jpg)

**Reading the gallery honestly.** The expert profiles differ in a stable, ordered way —
brightness rises A < C < B < D < E on most of these photographs, and the spread across
profiles at a neutral preset is 3–5 levels, the same order as a one-standard-deviation slider
move. The rows therefore demonstrate that **both condition paths are connected and produce
stable, ordered differences**, and that the expert label carries most of the visible change,
exactly as the probe table says. They do not demonstrate strong slider control, and they are
not a Lightroom reproduction: the input here is an already-rendered sRGB JPEG, so the DNG
development stage of the inference contract is bypassed for this demo.


## Discussion

**Strengths.** The pipeline is auditable end to end: every number traces to a manifest row, a
checkpoint and an `experiment_summary.json`, and the conditioning ladder shares one split,
crop rule and schedule. The model is small (1.3–2.0 M trainable parameters) and trains in 33–60
epochs on an 8 GB laptop GPU, yet reproduces unseen expert renditions at 20.05 dB PSNR —
clearly better than the same-capacity model that never sees a condition (17.85 dB).
Dropping the semantic prior was measured rather than assumed, and the detail metric caught a
blur regression that L1 alone rewarded.

**Limitations.**

- **200 source photographs, one seed.** The 0.003 L1 noise floor is larger than the gap
  between the top three models. No difference below ~0.003 in these tables should be treated
  as a result.
- **The sliders are nearly inert** (0.0022 mean output change for a shuffled preference
  vector). The demo exposes them because the training contract defines them, not because the
  model has learned to obey them.
- **Seven controls are an incomplete description of an edit.** Tone curves, HSL, clarity,
  local masks and crops are absent from `P`, so the same `(X, P, E)` can correspond to
  visibly different targets. That ambiguity caps what any conditioning on this vector can do.
- **256² crops, resized inference.** The app resizes to a 1024-pixel maximum dimension; there
  is no tiled, seam-safe full-resolution path, and no evidence yet that the model transfers to
  in-the-wild JPEGs (which bypass the validated RAW render entirely).
- **Pixel metrics only.** No LPIPS/SSIM or human preference study was run; L1 and PSNR are
  known to favour over-smoothing, which is precisely what the detail column exposed.

**Insights.** (i) Most of the conditioning gain comes from _who_ edited the photo, not from the
numeric vector — a result that should temper any claim about slider-accurate editing. (ii) A
frozen semantic prior is not free context: it hurt both architectures that used it.
(iii) Architecture gains in this task are about _where high frequencies come from_; the
SegFormer encoder only wins once a full-resolution path exists.

## Ethical Considerations

- **Dataset bias.** FiveK's five experts are anonymous professionals whose taste is one
  particular photographic culture; a model trained on them will read “good photograph” as
  “FiveK-style rendition”. Nothing here is a claim about universal aesthetics.
- **Consent and privacy.** The dataset contains people photographed in public and private
  scenes. We use only the released dataset, add no faces, and publish aggregates plus model
  weights, never per-subject crops of identifiable people.
- **Misrepresentation.** Automated “enhancement” can make a documentary image look
  retouched — a real integrity problem for photojournalism. The tool is presented as a learned
  approximation of an expert's edit, not as a faithful renderer or a Lightroom replacement.
- **Misuse of the claim.** The sliders look like controls. If a user is told “exposure +1”
  brightens their photo, this model will mostly disappoint them; the README, the demo and the
  sensitivity table all say so explicitly.
- **Cost.** One ladder run costs a few GPU-hours locally. Full-FiveK retraining (25,000
  renditions) is roughly 25× that per model and was deliberately not attempted without the
  storage plan in place.

## Conclusion

A compact U-Net conditioned on a seven-value Develop vector and an expert identity reproduces
held-out FiveK expert renditions at **masked L1 0.0850 / 20.05 dB PSNR** with a SegFormer
encoder and a detail skip, against **0.1128 / 17.85 dB** for the same-capacity image-only
baseline. The expert identity accounts for most of that gain; the seven numeric controls
currently contribute little, and swapping them changes the output by ~0.6 of an 8-bit level.
Two semantic-prior variants were worse than their twins at 50–60 % extra epoch time, and are
reported as negative results rather than dropped.

Future work, in priority order: (1) condition drop-out and slider randomisation so the
preference path is forced to matter; (2) a second seed and a paired bootstrap over sources
before believing any difference below 0.003 L1; (3) perceptual metrics and a small human
preference study, since L1 hides the blur it rewards; (4) the full 5,000-source download and
storage plan, then the same ladder at real scale; (5) tiled full-resolution inference.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Rcjot/color-engarde.git
   cd color-engarde
   ```
2. Create a virtual environment and install the package (Python 3.11+):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   python -m pip install -e ".[dev,ui,experiment]"
   ```
   On Linux/macOS use `source .venv/bin/activate`. For CUDA, install the PyTorch build that
   matches the local driver instead of the default wheel.
3. Run the test suite (no dataset required):
   ```powershell
   python -m pytest -q      # 87 passed
   ```
4. Download a dataset subset and build the manifests — this needs FiveK access and the cloned
   `third_party/fivek_utils/` utility:
   ```powershell
   python src/scripts/download_fivek_subset.py --train 200 --val 50 --test 100 --workers 4
   ```
   Then run notebooks `02B` (catalog export) → `03` (manifest join) → `04` (render, ICC,
   alignment, masks) → `05` (dataset) in `notebooks/data_exploration/`.
5. Train (config-driven; one file per model variant in `conf/`) by running the matching
   notebook, e.g. `10.1_segformer_unet_detail.ipynb`, which reads
   `conf/train_segformer_unet_detail.yaml` and writes its own experiment directory.
6. Launch the demo with the best package:
   ```powershell
   colorengarde-ui --checkpoint outputs/checkpoints/best_segformer_unet_detail_package.pt
   ```
   Add other variants with `--image-only-checkpoint`, `--expert-only-checkpoint`,
   `--expert-semantic-checkpoint` and `--semantic-checkpoint`; each is labelled by what its
   model actually consumes.

Weights are **not** committed (`outputs/` is git-ignored). They are produced by the training
notebooks under `outputs/checkpoints/`; `scripts/make_readme_figures.py` regenerates this
README's figures directly from those artifacts.

**requirements.txt** (also declared in `pyproject.toml`):

```text
torch>=2.1
transformers>=4.40
omegaconf>=2.3
rawpy>=0.19
tifffile>=2023.7
Pillow>=10.0
numpy>=1.24
opencv-python>=4.8
scikit-image>=0.21
scikit-learn>=1.3
pandas>=2.0
matplotlib>=3.7
tqdm>=4.66
pydantic>=2.0
gradio>=4.44
wandb>=0.17
```

## Reproducing the results

Every number in this README is regenerable from the artifacts these runs leave on disk.

| What                            | Where                                                                                 |
| ------------------------------- | ------------------------------------------------------------------------------------- |
| Catalog survey (25,000 rows)    | `data/metadata/full_catalog_develop_survey/`, notebook `02B`                          |
| Manifests and splits            | `data/metadata/manifests/fivek_subset_preprocessed_manifest.csv`, `…_group_split.csv` |
| Ladder runs (one dir per model) | `outputs/experiments/notebook07_5 … notebook10_2/`                                    |
| Per-run record                  | `experiment_summary.json`, `training_history.csv`, `test_per_sample_metrics.csv`      |
| Fair comparison                 | `outputs/experiments/notebook10_2_…/package_comparison_512crops.csv`                  |
| Deployment packages             | `outputs/checkpoints/best_*_package.pt`, `best_image_only_model.pt`, …                |
| Experiment tracking             | self-hosted W&B, run URLs inside every `experiment_summary.json`                      |

## References

[1] V. Bychkovsky, S. Paris, E. Chan, F. Durand. “Learning Photographic Global Tonal
Adjustment with a Database of Input/Output Image Pairs.” _CVPR_, 2011.

[2] O. Ronneberger, P. Fischer, T. Brox. “U-Net: Convolutional Networks for Biomedical Image
Segmentation.” _MICCAI_, 2015.

[3] E. Perez, F. Strub, H. de Vries, V. Dumoulin, A. Courville. “FiLM: Visual Reasoning with a
General Conditioning Layer.” _AAAI_, 2018.

[4] M. Gharbi, J. Chen, J. T. Barron, S. W. Hasinoff, F. Durand. “Deep Bilateral Learning for
Real-Time Image Enhancement.” _SIGGRAPH_, 2017.

[5] Y.-S. Chen, Y.-C. Wang, M.-H. Kao, Y.-Y. Chuang. “Deep Photo Enhancer: Unpaired Learning
for Image Enhancement from Photographs with GANs.” _CVPR_, 2018.

[6] E. Xie, W. Wang, Z. Yu, A. Anandkumar, J. M. Alvarez, P. Luo. “SegFormer: Simple and
Efficient Design for Semantic Segmentation with Transformers.” _NeurIPS_, 2021.

[7] B. Zhou et al. “Scene Parsing through ADE20K Dataset.” _CVPR_, 2017. (source of the frozen
SegFormer-B0 prior)

## GitHub Pages

Project site: [https://rcjot.github.io/color-engarde/](https://rcjot.github.io/color-engarde/)
