# Notebook Documentation

## Project Overview

This project explores supervised image-to-image learning for automatic photo color grading using the MIT-Adobe FiveK dataset.

The model receives an original photograph, seven Lightroom Develop preferences, and an expert identity. It predicts an edited RGB photograph resembling the corresponding expert rendition:

\[
\hat{Y}=f\_\theta(X,P,E)
\]

Where:

- \(X\): original RGB photograph rendered from its DNG.
- \(P\): seven numerical Lightroom Develop preferences.
- \(E\): expert identity (A, B, C, D, or E).
- \(\hat{Y}\): predicted expert-edited RGB photograph.
- \(Y\): corresponding expert-edited TIFF-derived target.

The current model is a U-Net-based image-to-image architecture with an MLP preference encoder, a learned expert embedding, and FiLM-style feature conditioning. It predicts the complete output image in one forward pass; it is not an autoregressive pixel-generation model.

Two things to keep in mind while reading this document:

1. **Every measured number below comes from the 200-source "available subset", not from the official 5,000-photograph dataset.** The full dataset has not been downloaded or preprocessed yet.
2. **The reusable code now lives in `src/colorengarde/`.** How much of it each notebook uses:

| Notebook   | Package usage                                                                                          |
| ---------- | ------------------------------------------------------------------------------------------------------ |
| 05, 07     | none — inline dataset/model, kept as the historical pipeline                                           |
| 08         | fully migrated: data, normalization, model, trainer, evaluation, packaging                             |
| 07.5       | package-backed: same cells as 08 plus the `run_model` dispatch for the unconditional model             |
| 07.6       | same driver with `expert_conditioned_unet`; three-way comparison against the 07.5 and 08 checkpoints   |
| 08.1       | same driver with `expert_semantic_conditioned_unet`; paired M1 → M6 comparison, M4 as context          |
| 08.5, 09.5 | package-backed inference (`load_model_package`, `get_model_class`, `constants`)                        |
| 09         | fully migrated: data, normalization, model, `FiveKTrainer`, packaging, plus the ADE20k label-map panel |
| 10         | fully migrated: config, data, model, `FiveKTrainer`, packaging; architecture/conditioning checks inline |
| 10.1       | same driver with `segformer_unet_detail_conditioned`; adds detail-pathway shape/fusion checks           |

New work should import from the package instead of copying cells.

---

## Dataset and metadata workflow

### What is actually on disk

| Tier             | Location                                                                    |                          Records | Notes                                       |
| ---------------- | --------------------------------------------------------------------------- | -------------------------------: | ------------------------------------------- |
| Nine-image pilot | `data/fivek_pilot/MITAboveFiveK/`                                           |         9 sources, 45 renditions | `debug` split; pipeline debugging only      |
| Available subset | `data/fivek_subset/`, `data/processed/fivek_available_subset_shared_input/` |    200 sources, 1,000 renditions | this is what every training run so far used |
| Full dataset     | `data/fivek_full/`                                                          | 5,000 sources, 25,000 renditions | **not downloaded**                          |

The manifests reflect the same three levels:

| File                                                                  |   Rows | Sources | `pair_available` |       `conditioned_training_eligible` |
| --------------------------------------------------------------------- | -----: | ------: | ---------------: | ------------------------------------: |
| `fivek_subset_manifest.csv` (catalog-wide, joined to available files) | 25,000 |   5,000 |            1,000 |                                   970 |
| `fivek_available_subset_manifest.csv`                                 |  1,000 |     200 |            1,000 |                                   970 |
| `fivek_subset_preprocessed_manifest.csv`                              |  1,000 |     200 |            1,000 |          970 (995 preprocessing `OK`) |
| `fivek_subset_group_split.csv`                                        |    966 |     198 |                — | train 614 / validation 158 / test 194 |

`fivek_subset_manifest.csv` already contains all 25,000 catalog records; only 1,000 of them have downloaded image pairs. Scaling up therefore means downloading files and re-running Notebook 04, not rebuilding the manifest.

### Dataset sources

Two resources have separate roles:

1. The Lightroom catalog (`fivek.lrcat`) supplies source/expert mappings and active Develop/XMP metadata.
2. The `MITAboveFiveK` utility supplies the working DNG and expert TIFF files used for preprocessing.

Keep the pilot, the subset, and the full download in separate roots:

```text
data/
├── fivek_pilot/
│   └── MITAboveFiveK/        # nine-image debug subset
├── fivek_subset/
│   └── MITAboveFiveK/        # the 200-source subset used for all training so far
└── fivek_full/
    └── MITAboveFiveK/        # train + val + test; 5,000 sources (not downloaded)
```

The utility-managed full dataset is expected to contain 5,000 DNGs and five expert TIFF renditions per source (up to 25,000 TIFF targets).

### Full download script

**Recommended file:** `src/scripts/download_fivek_full.py`

| Split     | Expected source photographs |
| --------- | --------------------------: |
| `train`   |                       3,500 |
| `val`     |                         500 |
| `test`    |                       1,000 |
| **Total** |                   **5,000** |

It requests experts `a` through `e`, verifies per-split counts, and checks that combined basenames are unique. The utility's split argument is `val` (not `validation`), and existing local files are skipped, so re-running resumes a partial download. Keep `src/scripts/download_fivek_pilot.py` for the `debug` split.

```bash
python src/scripts/download_fivek_full.py
```

The download and the catalog metadata extraction are independent; Notebook 03 needs both before it can build the full manifest.

---

## Notebook 01 — Lightroom Catalog Exploration

**File:** `01_lrcat_exploration.ipynb`
**Purpose:** Understand the SQLite catalog schema and determine how original photographs, virtual copies, expert collections, and metadata are represented.

- Inspect catalog tables and relationships between Lightroom images, source files, and virtual copies.
- Identify the collections corresponding to experts A–E.
- Investigate where Develop settings and XMP metadata are stored.

**Status:** Completed.

## Notebook 02 — Develop Parameter Mapping (pilot)

**File:** `02_develop_parameter_mapping.ipynb`
**Purpose:** Explore the pilot catalog/XMP mapping and extract active Develop settings for the pilot source photographs.

- Decode XMP metadata stored in the catalog.
- Parse RDF descriptions and identify active settings (`crs:HasSettings=True`).
- Associate Lightroom records with expert collection membership.
- Audit missing or ambiguous settings instead of assuming every stored XMP value is an active edit.

**Status:** Completed for the pilot; superseded by Notebook 02B for full-catalog export.

## Notebook 02B — Full Catalog Develop-Settings Survey and Record-Level Export

**File:** `02B_full_catalog_develop_parameter_survey.ipynb`
**Purpose:** Inspect the full A–E Lightroom collections and export one row per unique (source photograph, expert, Lightroom image) mapping. Catalog-only; needs no DNG/TIFF download.

Responsibilities:

- Read the catalog read-only.
- Resolve expert identity from collection membership, never from `copyName`.
- Accept a Develop block only when exactly one RDF description is `crs:HasSettings=True`.
- Preserve the full active settings dictionary, plus explicit missing/non-numeric markers for the seven controls.
- Emit aggregate coverage, mapping-quality, property-inventory, and record-level audit reports.

### Seven-control preference vector

1. Exposure (`pref_exposure`)
2. Contrast (`pref_contrast`)
3. Temperature (`pref_temperature`)
4. Tint (`pref_tint`)
5. Shadows (`pref_shadows`)
6. Vibrance (`pref_vibrance`)
7. Saturation (`pref_saturation`)

### Measured results (full catalog, executed)

| Quantity                          |  Value |
| --------------------------------- | -----: |
| Expected expert renditions        | 25,000 |
| Distinct source photographs       |  5,000 |
| Rows in record-level export       | 25,000 |
| Valid active-settings records     | 24,204 |
| Complete seven-control vectors    | 24,188 |
| Catalog-side conditioned-eligible | 24,188 |

Per-expert valid active settings: A 4,276 / B 5,000 / C 5,000 / D 4,928 / E 5,000. Experts A and D must not be excluded wholesale; eligibility is per rendition. A further 16 records fail only the seven-value completeness check.

**Outputs** (`data/metadata/full_catalog_develop_survey/`, all present):

- `catalog_record_level_develop_metadata.csv` / `.jsonl` — 25,000 rows with the seven `pref_*` columns and the full settings dictionary.
- `catalog_record_level_metadata_summary.csv`, `catalog_image_expert_audit.csv`, `catalog_mapping_quality_summary.csv`, `catalog_xmp_status_summary.csv`, plus control-inventory CSVs.
- `full_catalog_survey_summary.json` — run scope and totals.

**Status:** Completed; record-level export generated from the local `fivek.lrcat`.

## Notebook 03 — Full Dataset Manifest Integration

**File:** `03_dataset_manifest_integration.ipynb`
**Purpose:** Join the 02B record-level export with the utility-managed DNG and Expert A–E TIFF inventory.

- Match each catalog record to exactly one DNG and one expert TIFF by normalized stem plus expert letter.
- Require a unique catalog mapping; attach the seven preference fields.
- Preserve unresolved rows with explicit blocking reasons.
- Set `conditioned_training_eligible` from _both_ catalog-side metadata and file availability.
- Export CSV and JSONL manifests.

**Outputs:** `data/metadata/manifests/fivek_full_manifest.csv` and `.jsonl` — **not yet generated** (needs the full download).

The `fivek_subset_*` manifests used by the training notebooks were produced by this same notebook against the available files: 1,000 of the 25,000 catalog records currently have image pairs.

A filename match or a file-existence check does not prove pixel-level correspondence; alignment and visual validation remain part of Notebook 04.

**Status:** Executed for the available subset. Full run pending on the download.

## Notebook 04 — Image Preprocessing

**File:** `04_image_preprocessing.ipynb`
**Purpose:** Convert DNGs and expert TIFFs into consistent, aligned image pairs suitable for training.

- Render each unique source DNG once into an RGB input.
- Convert expert TIFF targets into the common working color representation using their embedded ICC profiles.
- Align each target to its input; save validity masks for pixels affected by alignment boundaries.
- Write a preprocessed manifest with paths, status, and diagnostics.

### Pilot results and the full-dataset storage blocker

The nine-image pilot produced 9 unique inputs and 45 targets, mean valid-pixel ratio ≈ 99.29%, and consumed ≈ 2.70 GiB (inputs ≈ 451.59 MiB, targets ≈ 2,300.21 MiB, masks/previews ≈ 8.72 MiB).

A naive linear extrapolation to 5,000 sources is ≈ 1.46 TiB — far too large for the current full-resolution output policy on available storage.

### Required update before full preprocessing

Test a storage-conscious 16-bit policy on the existing pilot: maximum dimensions around 1024 and 1536, resizing input, aligned target, and mask consistently (nearest-neighbour for masks). Keep the stored-image resolution decision separate from the 256×256 training crop.

**Status:** Completed for the available subset. The full run is blocked on the storage policy and on the download.

## Notebook 05 — PyTorch Dataset and DataLoader

**File:** `05_pytorch_dataset_dataloader.ipynb`
**Purpose:** Prepare preprocessed pairs and conditioning tensors for training.

- Load the Notebook 04 manifest and the seven preference columns plus expert identity.
- Filter to `conditioned_training_eligible` with successful preprocessing.
- Keep all expert renditions of one source in one split.
- Fit normalization on training rows only, reuse it elsewhere.
- Return input image, `[7]` preference vector, expert ID, target, validity mask, identifiers.
- Apply synchronized crops to input, target, and mask.

| Component           | Shape / type |
| ------------------- | ------------ |
| Input image         | `[3, H, W]`  |
| Develop preferences | `[7]`        |
| Expert ID           | Integer 0–4  |
| Target image        | `[3, H, W]`  |
| Validity mask       | `[1, H, W]`  |

These behaviors now live in the package — `colorengarde.data.dataset.FiveKConditionedDataset`, `load_rgb_tiff`, `crop_triplet`, `pad_minimum`, `make_dataloader` — and `colorengarde.data.normalization.PreferenceNormalization` owns the normalization statistics. Notebook 05 kept its inline copy; Notebook 08 imports the package versions.

**Status:** Pilot and subset runs complete; the package implementations are the ones used downstream.

## Notebook 06 — Color Pipeline Validation

**File:** `06_color_pipeline_validation.ipynb`
**Purpose:** Diagnose RAW rendering, alignment, color management, precision, clipping, and preprocessing quality.

The image checks produced useful pilot results. The RAW-metadata diagnostic is incomplete because `rawpy 0.28.0` does not expose `raw.metadata`; this does not block the basic preprocessing path.

**Status:** Partially completed; diagnostic follow-up only where it affects preprocessing decisions.

## Notebook 07 — U-Net Architecture and Training (smoke / overfit)

**File:** `07_unet_architecture_and_training.ipynb`
**Purpose:** Implement and sanity-check the image-to-image model.

- Image-only U-Net overfit test on three fixed sources for one fixed expert (`TARGET_EXPERT = "A"`), batch = all three, 300 epochs.
- Preference-conditioned U-Net with MLP preference encoder, expert embedding, and FiLM modulation.
- Masked L1 loss, preference/expert gradient checks, and output-sensitivity checks.

Reported image-only overfit: L1 0.290604 initial → 0.007686 after training, against a copy-input baseline of 0.063818. This shows the pipeline can memorise a tiny subset; it says nothing about generalization, and it is **not** the image-only baseline for the ablation (that is Notebook 07.5).

The notebook still defines `DoubleConv`, `FiLM`, and `ConditionedUNet` inline; the package equivalents are in `colorengarde.models.unet`.

**Status:** Implemented and executed. Kept as the architecture/smoke-test notebook.

## Notebook 07.5 — Image-only baseline (complete on the available subset)

**File:** `07.5_image_only_baseline_training.ipynb`
**Implementation plan:** `docs/misc/07_5_image_only_baseline_implementation.md` (git-ignored)
**Config:** `conf/train_image_only.yaml`
**W&B run:** https://forge.coreweave.com/wandb/joshuardh-mindanao-state-university/color-engarde/runs/fz4smztr

**Purpose:** the mandatory conditioning ablation from AGENTS §6.7 — train \(g\_\phi(X)\) with no preference vector and no expert ID, on the _same_ 614 / 158 / 194 records and the same schedule as Notebook 08, then compare held-out masked L1 and PSNR.

Why it exists: five renditions share one input image, so an unconditional model can learn the marginal across experts. Without this baseline, Notebook 08's numbers cannot be attributed to conditioning.

Implemented as a package driver, like Notebook 08:

- `colorengarde.models.unet.ImageOnlyUNet` — plain U-Net, `architecture_name = "image_only_unet"`, `accepts_conditions = False`, `forward(self, image)` only.
- `colorengarde.models.registry.run_model(model, image, preferences, expert_ids)` — one forward entry point; it drops the condition arguments for image-only models. `FiveKTrainer` and `ColorGrader` both use it.
- Checkpoints store the model's own `architecture_name`; `load_model_package` builds the right class (no `preference_dim`/`condition_dim` kwargs for the plain U-Net).
- Hyperparameters, seed, patience and W&B settings come from `conf/train_image_only.yaml`; artifacts stay under `outputs/experiments/notebook07_5_image_only_baseline/`.

### Result (available subset)

| Quantity                     |                                             Value |
| ---------------------------- | ------------------------------------------------: |
| Trainable parameters         | 1,942,611 (conditioned: 2,041,139 → ratio 1.0507) |
| Records (train / val / test) |                                   614 / 158 / 194 |
| Sources (train / val / test) |                                     126 / 32 / 40 |
| Epochs                       |  41 run of 60 requested (early stop, patience 12) |
| Best epoch                   |                                                29 |
| Best validation masked L1    |                                          0.090592 |
| **Test masked L1**           |                                      **0.112792** |
| **Test masked PSNR**         |                                    **17.8489 dB** |
| Seeds                        |                                                 1 |

### Comparison with Notebook 08

| Metric           |  08 (P, E) | 07.5 (X only) |  Δ (07.5 − 08) |
| ---------------- | ---------: | ------------: | -------------: |
| Test masked L1   |   0.091750 |      0.112792 |  **+0.021042** |
| Test masked PSNR | 19.3738 dB |    17.8489 dB | **−1.5249 dB** |

Reading: on this split, removing the preference vector and expert identity costs about 0.021 masked L1 (~23% relative) and 1.5 dB. The conditioned model is also given the larger capacity, and both runs use a single seed, so the honest summary is _"conditioning helps on the 200-source subset with a 5% capacity advantage and one seed"_ — not a general claim. The full ladder is 08 0.0918 < 07.6 0.0964 < 08.1 0.0984 < 09 0.1009 < 07.5 0.1128 on test L1.

The image-only package (`outputs/checkpoints/best_image_only_model.pt`) is also selectable in the Gradio UI as **Image-only baseline** (`--image-only-checkpoint`): the Develop sliders are disabled, one rendition is generated, and the comparison viewer hides the A–E chips.

**Status:** Complete for the available subset; artifacts and W&B run recorded. Generalization is still untested (pilot-scale data).

## Notebook 07.6 — Expert-only baseline: (X, E)

**File:** `07.6_expert_only_baseline_training.ipynb`
**Config:** `conf/train_expert_only.yaml` (`architecture: expert_conditioned_unet`)

**Purpose:** the middle rung of the conditioning ladder — train `f(X, E)` on the same 614 / 158 / 194 records, split, and schedule as Notebooks 07.5 and 08, so the gain from knowing _which expert_ can be separated from the gain from the seven Develop values.

| Model                 | Inputs                | Notebook |
| --------------------- | --------------------- | -------- |
| Plain U-Net (M0)      | `X`                   | 07.5     |
| **Expert-only**       | **`X, E`**            | **07.6** |
| FiLM-conditioned (M3) | `X, P, E`             | 08       |
| Semantic + FiLM (M5)  | `X, P, E` + SegFormer | 09       |

### Implementation

`colorengarde.models.unet.ExpertConditionedUNet` (registry key `expert_conditioned_unet`):

- Encoder, decoder, channel widths (`base_channels`), GroupNorm layout and sigmoid output head are identical to the plain U-Net.
- One `nn.Embedding(5, expert_embedding_dim)` plus two `32 -> 3` heads produce a per-expert global affine transform of the **input**: `x = image * (1 + gain(E)) + bias(E)`.
- No preference encoder, no condition projection, no FiLM. Parameter cost: **+358** over M0 at `base_channels=16` (1,942,969 vs 1,942,611, +0.018%); 4.8% below M3 (2,041,139).
- `gain` is 1 and `bias` is 0 at initialisation, so training starts at exactly M0's function.
- Why the input and not a feature map: every convolution here is followed by GroupNorm, which normalises away spatially constant offsets. An expert bias added at the bottleneck is cancelled to float error and measures ~1e-7 gradient per step — it never learns. That mistake was tried first and rejected by a test.

### Interfaces

- `run_model(model, image, preferences, expert_ids)` dispatches on each class's `conditioning_inputs`: `("image",)`, `("image", "expert_ids")`, or `("image", "preferences", "expert_ids")`. Unused arguments are dropped, so a preference vector can never reach this model.
- `ConditionedUNet` / `SemanticConditionedUNet` / `ImageOnlyUNet` are untouched and keep their contracts.
- `ColorGrader.predict(image, preferences=None, expert=...)` validates only what the checkpoint consumes; `uses_preferences` / `uses_expert` expose the capability.
- Gradio: `--expert-only-checkpoint` adds it as **Expert-only baseline** — Develop sliders disabled, but all five expert renditions are generated (the expert id _does_ change the output).
- Package: `architecture_name: expert_conditioned_unet`, `conditioning: expert_only`, `expert_count`, `expert_embedding_dim`; preference order/mean/std kept as metadata for the shared loader.

### Result (available subset, re-run 2026-12-05)

| Quantity                     |                                            Value |
| ---------------------------- | -----------------------------------------------: |
| Records (train / val / test) |                                  614 / 158 / 194 |
| Trainable parameters         |          1,942,969 (+358 vs M0, 98,170 below M3) |
| Epochs                       | 51 run of 60 requested (early stop, patience 12) |
| Best epoch                   |                                               39 |
| Best validation masked L1    |                                         0.088892 |
| **Test masked L1**           |                                     **0.096368** |
| **Test masked PSNR**         |                                    **18.981 dB** |
| Expert A / E test L1         |                                  0.0997 / 0.0931 |
| Mean epoch time              |                                          43.56 s |
| Seeds                        |                                                1 |

| Metric           |   07.5 (X) | 07.6 (X, E) |             Δ (07.6 − 07.5) |
| ---------------- | ---------: | ----------: | --------------------------: |
| Test masked L1   |   0.112792 |    0.096368 | **−0.016424** (14.6% lower) |
| Test masked PSNR | 17.8489 dB |   18.981 dB |               **+1.132 dB** |

Against the fully conditioned model (08, 0.091750) the expert-only model is 0.004618 (5.0%) worse: knowing _which_ expert explains part of the gap, the seven Develop values explain the rest. All three use one seed, so a ~0.003 L1 difference is the noise floor.

Package: `outputs/checkpoints/best_expert_only_model.pt`; W&B run `rqd1efk0`. Unit tests cover the model contract, the dispatcher, the parameter budget, the package round-trip, the trainer and the UI wiring (49 tests in the suite).

**Status:** complete for the available subset. The earlier smoke verdict (pipeline works) stands; this is the first trained number for the rung.

## Notebook 08.1 — Expert-only semantic: (X, E) + SegFormer (M6)

**File:** `08.1_expert_semantic_conditioned_training.ipynb`
**Config:** `conf/train_expert_semantic.yaml` (`architecture: expert_semantic_conditioned_unet`)

**Purpose:** the semantic counterpart of the expert-only baseline. M6 takes `(X, E)`, keeps M1's expert conditioning unchanged, and adds M4's frozen ADE20k SegFormer prior fused into encoder stage 1. The one difference from M1 is the semantic branch, so the paired M1 → M6 comparison measures what scene structure adds to an expert-conditioned model without preferences.

| Model  | Inputs     | Prior   | Notebook |
| ------ | ---------- | ------- | -------- |
| M0     | `X`        | no      | 07.5     |
| M1     | `X, E`     | no      | 07.6     |
| **M6** | **`X, E`** | **yes** | **08.1** |
| M3     | `X, P, E`  | no      | 08       |
| M4     | `X, P, E`  | yes     | 09       |

### Implementation

`colorengarde.models.unet.ExpertSemanticConditionedUNet` (registry key `expert_semantic_conditioned_unet`):

- `ExpertConditionedUNet` backbone and expert path: `nn.Embedding(5, 32)` → `32 → 3` gain/bias → `x * (1 + gain(E)) + bias(E)`, identity at init. No preference encoder, no FiLM.
- `SegFormerPriorMixin`, extracted from M4 so both models share **one** implementation of the frozen `nvidia/segformer-b0-finetuned-ade-512-512` branch, the 512-px bilinear resize, the ImageNet normalisation and the `1×1 → GroupNorm → ReLU` projection/fusion. M4 was refactored onto the mixin and verified bit-identical against a pre-refactor reference output (md5 match), so the extraction changed no behaviour.
- Fusion happens at **encoder stage 1 only**: `e1 = fuse(enc1(conditioned), project(segformer(raw_image)))`. The frozen branch always sees the untransformed image, as in M4.
- Trainable parameters: **1,945,961** — +2,992 over M1 and 98,170 below M4. The real cost is compute: epoch time roughly doubles (measured 33–35 s/epoch vs ~17 s for M1 at the same batch cap).

### Interfaces

- `conditioning_inputs = ("image", "expert_ids")`; `run_model` drops preferences, so the “slider move is a no-op” property is structural.
- Package: `architecture_name: expert_semantic_conditioned_unet`, `conditioning: expert_only_semantic`, plus `segformer_model_name`, `semantic_input_size`, `expert_count`, `expert_embedding_dim`. The loader adds the SegFormer keys for any architecture name containing `semantic`.
- Gradio: `--expert-semantic-checkpoint` → **"Expert-only semantic"** (sliders disabled, five expert renditions, the prior is part of the model).

### Result (available subset, re-run 2026-12-05)

| Quantity                     |                                            Value |
| ---------------------------- | -----------------------------------------------: |
| Records (train / val / test) |                                  614 / 158 / 194 |
| Trainable parameters         |      1,945,961 (+2,992 over M1; 98,170 below M4) |
| Epochs                       | 52 run of 60 requested (early stop, patience 12) |
| Best epoch                   |                                               40 |
| Best validation masked L1    |                                         0.083235 |
| **Test masked L1**           |                                     **0.098377** |
| **Test masked PSNR**         |                                    **18.783 dB** |
| Expert A / E test L1         |                                  0.0941 / 0.0949 |
| Mean epoch time              |                      66.36 s (vs 43.56 s for M1) |
| Seeds                        |                                                1 |

| Metric           | M1 (X, E) | M6 (X, E + prior) |                   Δ |
| ---------------- | --------: | ----------------: | ------------------: |
| Test masked L1   |  0.096368 |          0.098377 | **+0.002009 worse** |
| Test masked PSNR | 18.981 dB |         18.783 dB |       **−0.198 dB** |
| Mean epoch time  |   43.56 s |           66.36 s |         **+22.8 s** |

The frozen prior did not help the expert-conditioned model either: 0.002 worse on test L1 at +52% epoch time, with M6's _validation_ loss lower (0.0832 vs 0.0889) — the same train/validation-vs-test inversion the fully conditioned pair shows (08 vs 09). For context, M6 is 0.0025 better than M4 (0.100871): on this subset the semantic prior cost the fully conditioned model more than the seven Develop values would have gained back.

Package: `outputs/checkpoints/best_expert_semantic_model.pt`; W&B run `qj0v6l6z`.

**Status:** complete for the available subset. As with 09, this is a negative result for the semantic branch, not a bug: report it as such.

## Notebook 08 — Conditioned Full Training, Selection, and Held-out Evaluation

**File:** `08_conditioned_full_training_and_evaluation.ipynb`
**Purpose:** Train \(f\_\theta(X,P,E)\) on the training split, select the checkpoint on validation masked L1, then evaluate that checkpoint exactly once on the held-out test split.

**Now a thin driver over the package.** The notebook validates manifests with `colorengarde.data.manifest` / `.splitting`, loads `PreferenceNormalization`, builds the `FiveKConditionedDataset` and loaders, instantiates `colorengarde.models.ConditionedUNet`, and delegates training, early stopping, checkpointing, and logging to `colorengarde.training.FiveKTrainer`. Test evaluation uses `colorengarde.training.evaluate.evaluate_model`, cross-checked against per-sample `batch_metrics`. All hyperparameters come from `conf/train.yaml`; the notebook still instantiates `ConditionedUNet` directly, so the `architecture` key is not honoured here (see the audit), but the schedule is. Optional Weights & Biases logging is driven by `experiment.wandb`.

Environment overrides for smoke runs: `FIVEK_PROJECT_ROOT`, `FIVEK_CONFIG_PATH`, `FIVEK_NUM_EPOCHS`, `FIVEK_MAX_TRAIN_BATCHES`, `FIVEK_WANDB`, `FIVEK_OUTPUT_DIR`, `FIVEK_PACKAGE_PATH`.

### Measured result (available subset)

Produced by the migrated notebook under the shared trainer (`FiveKTrainer`), re-run on 2026-12-05. The earlier self-contained run (62 epochs, test L1 0.084386) is superseded; its raw checkpoint survives as `best_conditioned_unet.pt` but is no longer the run of record.

| Quantity                     |                                            Value |
| ---------------------------- | -----------------------------------------------: |
| Architecture                 |      `conditioned_unet_film`, `base_channels` 16 |
| Trainable parameters         |                                        2,041,139 |
| Records (train / val / test) |                                  614 / 158 / 194 |
| Sources (train / val / test) |                                    126 / 32 / 40 |
| Epochs                       | 50 run of 60 requested (early stop, patience 12) |
| Best epoch                   |                                               38 |
| Best validation masked L1    |                                         0.085491 |
| **Test masked L1**           |                                     **0.091750** |
| **Test masked PSNR**         |                                   **19.3738 dB** |
| Expert A / E test L1         |                                  0.0882 / 0.0901 |
| Mean epoch time              |                                          43.16 s |
| Seeds                        |                                                1 |

Artifacts: `outputs/experiments/notebook08_conditioned_full_training/` (`best_checkpoint.pt` = this run; `best_conditioned_unet.pt` = the superseded 62-epoch raw checkpoint) and the deployment package `outputs/checkpoints/best_model_package.pt` (best epoch 38). W&B run `3by37er7`.

Protocol: validation selects the checkpoint, test is read once, all five expert renditions of a source stay in one split. These are 200-source numbers — not a generalization claim about FiveK.

**Status:** Complete for the available subset; re-runs regenerate the artifacts through the package.

## Notebook 08.5 — Inference with the Notebook 08 Model

**File:** `08.5_inference_with_notebook08_model.ipynb`
**Purpose:** Re-evaluate an existing Notebook 08 checkpoint without retraining, and write a self-contained inference record.

- Records the source checkpoint and its SHA-256 so the artifact is traceable.
- Runs the 194-pair test split and writes `inference_summary.json` plus per-sample metrics and a preview strip.

**Measured result (pre-retrain):** test masked L1 0.084386, PSNR 20.0388 dB, 194 pairs / 40 sources — matching the _62-epoch_ Notebook 08 run, because the notebook scores `best_conditioned_unet.pt`.

That record is now stale: Notebook 08 was re-run (50 epochs, test L1 0.091750) and the notebook's provenance guard compares inference against the live summary, so a run today stops at `RuntimeError: Inference does not reproduce the Notebook 08 test metrics`. Point it at `best_checkpoint.pt` (or relax the guard) and re-run before citing an inference number.

**Status:** Complete.

## Notebook 09 — Semantic-Conditioned Full Training and Evaluation (experiment)

**File:** `09_semantic_conditioned_full_training_and_evaluation.ipynb`
**Config:** `conf/train_semantic.yaml` (`architecture: semantic_conditioned_unet`)
**Purpose:** Test whether a frozen semantic prior helps the conditioned model.

- `SemanticConditionedUNet` subclasses `ConditionedUNet`: a frozen SegFormer-B0 (ADE20k, 512 px input) produces class probabilities, which are projected to `base_channels` and fused into the first encoder stage; the FiLM path is unchanged.
- Frozen branch: 3,752,694 parameters; trainable model: 2,044,131 (vs 2,041,139 for Notebook 08 — 2,992 more).
- Same records, split, crop, schedule, and `base_channels` as Notebook 08.

### Result: no improvement on this subset

| Metric                    | Notebook 08 (Conditioned) | Notebook 09 (Semantic) |   Δ (09 − 08) |
| ------------------------- | ------------------------: | ---------------------: | ------------: |
| Best epoch                |                        38 |                     38 |             0 |
| Best validation masked L1 |                  0.085491 |               0.090805 |     +0.005314 |
| Test masked L1            |                  0.091750 |               0.100871 | **+0.009121** |
| Test masked PSNR          |                19.3738 dB |              18.434 dB | **−0.940 dB** |
| Expert A test L1          |                  0.088233 |               0.105005 |     +0.016772 |
| Expert E test L1          |                  0.090134 |               0.095682 |     +0.005548 |
| Mean epoch time           |                   43.16 s |                69.65 s |      +26.49 s |

Both columns are now the same code path (migrated notebooks on `FiveKTrainer`, `conf/train.yaml` and `conf/train_semantic.yaml`, 60-epoch budget). An earlier pair of runs (08 0.084386 at epoch 62, 09 0.103028 at epoch 54) was produced by two different training loops and is superseded.

Source: `outputs/experiments/notebook09_semantic_conditioned_full_training/` (`experiment_summary.json`, `notebook08_vs_notebook09_comparison.csv`); W&B run `mcb6wat1`.

The semantic variant is slower and worse in test reconstruction at equal width, while its _validation_ loss is higher too (0.0908 vs 0.0855) — so with the 60-epoch budget the earlier "validation nearly tied" reading no longer holds. The honest reading: on 198 sources with 256×256 crops, a frozen 512-px ADE20k prior does not add usable signal, and its extra cost is real. The same pattern shows in the preference-free pair (08.1 vs 07.6). Keep it as a documented negative result; do not present it as an improvement.

**Status:** re-run on 2026-12-05 under the shared trainer, and the table above is that run. One caveat about the saved outputs: the file's last recorded execution ended in a device-mismatch error in the packaging round-trip (`load_model_package` defaulted to CPU); the cell has since been fixed, so the notebook's saved outputs are stale and its final two sections (ColorGrader acceptance, 08-vs-09 table) did not execute in that session. The package was still written, because the save precedes the failing load.

## Notebook 09.5 — Inference with the Notebook 09 Model

**File:** `09.5_inference_with_notebook09_semantic_model.ipynb`
**Purpose:** Same inference-only protocol as 08.5, against `outputs/checkpoints/best_semantic_model_package.pt`.

**Measured result (pre-retrain):** test masked L1 0.103028, PSNR 18.4743 dB, 194 pairs / 40 sources, best epoch 54 — matching the 54-epoch Notebook 09 run that `best_semantic_model_package.pt` used to hold. Notebook 09 has since been re-run (best epoch 38, test L1 0.100871) and rewrote that package, so this inference record is stale; re-run the notebook to refresh it.

**Status:** Complete.

## Notebook 10 — SegFormer Encoder + Conditioned U-Net Decoder (M7)

**File:** `10_segformer_encoder_unet_decoder.ipynb`
**Config:** `conf/train_segformer_unet.yaml` (`architecture: segformer_unet_conditioned`)
**Purpose:** Test whether a hierarchical transformer encoder with a convolutional decoder beats the M3 convolutional U-Net.

- New architecture, not a semantic-prior variant: the convolutional encoder (`enc1..enc4`, `bottleneck`) is **removed**. A pretrained SegFormer-B0 (`SegformerModel`, no ADE20k decode head) supplies four hierarchical feature maps; a new decoder projects (2b/4b/8b/8b), upsample-fuses with 3×3 convs and double-convs, and refines to full resolution. FiLM is applied at the bottleneck and at every fusion output.
- Conditioning is the M3 mechanism unchanged: seven preferences → MLP, expert → embedding, concatenated, projected to `condition_dim`, used by `FiLM`.
- Encoder trainability is configurable (`frozen` default / `partial` / `full`); `frozen` keeps the 3,319,392 backbone parameters out of the optimizer and forces `eval()`. Trainable decoder + conditioning at `base_channels=16`: 1,288,355 (M3: 2,041,139).
- Same records, split, crop, loss, batch size, LR, schedule and checkpoint-selection rule as Notebooks 08 and 09.
- Architecture and conditioning checks (four stage shapes, full-resolution RGB output, no segmentation logits, gradient reach, preference/expert sensitivity, batch 1 and 4, frozen-encoder check) run before training; the test split is evaluated once after selection.
- Artifacts: `outputs/experiments/notebook10_segformer_unet/` (`experiment_summary.json`, `training_history.csv`, `test_per_*_metrics.csv`, preview panel, `m3_m4_m7_comparison.csv`), package at `outputs/checkpoints/best_segformer_unet_package.pt`. Gradio: `--segformer-unet-checkpoint`.
- Design notes and limitations: `docs/model_m7_segformer_unet.md`.

### Measured result (full 60-epoch run)

| Metric | M3 (Notebook 08) | M4 (Notebook 09) | **M7 (Notebook 10)** |
| --- | ---: | ---: | ---: |
| Trainable parameters | 2,041,139 | 2,044,131 | 1,288,355 |
| Best epoch | 38 | 38 | 50 |
| Best validation masked L1 | 0.085491 | 0.090805 | **0.076718** |
| Test masked L1 | 0.091750 | 0.100871 | **0.088990** |
| Test masked PSNR | 19.374 dB | 18.434 dB | 19.357 dB |
| Expert A test L1 | 0.088233 | 0.105005 | 0.088062 |
| Expert E test L1 | 0.090134 | 0.095682 | 0.088373 |
| Mean epoch time | 43.16 s | 69.65 s | 64.93 s |

Source: `outputs/experiments/notebook10_segformer_unet/` (`experiment_summary.json`, `m3_m4_m7_comparison.csv`).

Read this carefully rather than as a win: M7's masked L1 is lower than M3's at every
level (validation, test, both experts) while PSNR is marginally *worse* (−0.017 dB), and
the generated renditions look **blurry** — the usual failure mode of optimising a pixel
mean. Lower L1 with worse perceived sharpness is consistent with the model producing a
smoothed prediction, so the metric gain does not establish better photographic quality.
That observation is what Notebook 10.1 (M7.1, high-resolution detail skip) exists to test.

**Status:** full 60-epoch run complete (best epoch 50). M7 is not yet adopted over M3: the
L1 improvement is real on this split, the sharpness regression is visible, and no
perceptual metric has been recorded.

## Notebook 10.1 — SegFormer Encoder + Detail Skip (M7.1)

**File:** `10.1_segformer_unet_detail.ipynb`
**Config:** `conf/train_segformer_unet_detail.yaml` (`architecture: segformer_unet_detail_conditioned`)
**Purpose:** Test whether a high-resolution convolutional detail pathway improves M7.

- Additive rung: `SegformerUNetDetailConditioned` subclasses M7 and adds two detail maps computed **from the RGB input** — `detail_half` (`avg_pool(2)` + double conv, `H/2`) and `detail_full` (double conv at native resolution, `H`). They are concatenated into the two final decoder fusion blocks (`refine_mid`, `refine_full`), widened from 32 to 40 input channels.
- Detail branch is unconditioned and no FiLM stage is added: the FiLM set is exactly M7's. Encoder stays frozen. Everything else (data, split, crops, loss, optimizer, schedule, seed, checkpoint rule) is M7.
- Parameters: +6,256 trainable over M7 (1,294,611 vs 1,288,355 at `base_channels=16`), frozen backbone 3,319,392 unchanged.
- Notebook adds detail-pathway checks (map shapes, fusion-site capture via forward hooks, FiLM-set identity) before training; the comparison table covers M3, M4, M7 and M7.1.
- Artifacts: `outputs/experiments/notebook10_1_segformer_unet_detail/`, package `outputs/checkpoints/best_segformer_unet_detail_package.pt`. Gradio: `--segformer-unet-checkpoint` (labelled "SegFormer U-Net").
- Design notes: `docs/model_m7_1_segformer_unet_detail.md`.

**Status:** implemented and verified (14 new tests + 1-epoch smoke run through the notebook cells); no full run recorded yet. The research question is narrow — does the detail skip reduce masked L1 vs M7 — and a negative result is a perfectly good outcome.

---

## Shared training infrastructure

Added after the notebooks were first written; new experiments should use it instead of copying cells.

- **Configuration:** `conf/train.yaml` holds an `experiment` block (epochs, output dir, W&B) and a `hyperparams` block (patch size, width, batch, LR, patience, seed). Load with `colorengarde.training.config.load_experiment_config`; the schema is a structured OmegaConf config, so unknown keys and wrong types fail loudly. Validate and echo the resolved YAML with `colorengarde-train --config conf/train.yaml`.
- **Trainer:** `colorengarde.training.FiveKTrainer` owns AMP, gradient clipping, `ReduceLROnPlateau`, early stopping, validation-based checkpoint selection, history/metadata JSON, and optional W&B logging (losses, PSNR, learning rate, timings, input | target | prediction panels). The run URL is written into `experiment_metadata.json` and into every checkpoint.
- **Packages:** `colorengarde.models.package` saves and loads deployment checkpoints with architecture name, preference order, normalization statistics, expert mapping, and image limits. A checkpoint without that metadata is not a usable artifact.

---

## Overall Workflow and Current Status

| Stage | Component                | Responsibility                                | Current status                                                                              |
| ----- | ------------------------ | --------------------------------------------- | ------------------------------------------------------------------------------------------- |
| 1     | Notebook 01              | Understand Lightroom catalog structure        | Completed                                                                                   |
| 2     | Notebook 02              | Pilot Develop-parameter mapping               | Completed for pilot                                                                         |
| 3     | Notebook 02B             | Full-catalog record-level metadata export     | **Completed** (25,000 rows)                                                                 |
| 4     | `download_fivek_full.py` | Download train/val/test with experts A–E      | Script ready; full download not started                                                     |
| 5     | Notebook 03              | Join catalog metadata with DNG/TIFF inventory | Available subset done; full run pending download                                            |
| 6     | Notebook 04              | Rendering, alignment, validity masks          | Available subset done; storage policy required before full run                              |
| 7     | Notebook 05              | Dataset and DataLoaders                       | Done for subset; package version in use                                                     |
| 8     | Notebook 06              | Color-pipeline diagnostics                    | Partially completed                                                                         |
| 9     | Notebook 07              | U-Net smoke / overfit checks                  | Completed                                                                                   |
| 10    | Notebook 07.5            | Image-only baseline (ablation)                | **Completed on subset** (test L1 0.1128 vs 0.0918 conditioned)                              |
| 10b   | Notebook 07.6            | Expert-only baseline (X, E)                   | **Completed on subset** (test L1 0.0964, 51 epochs)                                         |
| 10c   | Notebook 08.1            | Expert-only semantic M6 (X, E + SegFormer)    | **Completed on subset** (test L1 0.0984, 52 epochs)                                         |
| 11    | Notebook 08              | Conditioned training, selection, test         | **Completed on subset** (test L1 0.0918, best epoch 38)                                     |
| 12    | Notebook 08.5            | Inference-only rerun of the 08 checkpoint     | Inference record predates the retrain; guard now fails until it scores `best_checkpoint.pt` |
| 13    | Notebook 09              | Semantic-conditioned variant                  | **Completed on subset** (test L1 0.1009, best epoch 38)                                     |
| 14    | Notebook 09.5            | Inference-only rerun of the 09 checkpoint     | Inference record predates the retrain; re-run to refresh                                    |
| 15    | Full-dataset training    | Scale beyond 200 sources                      | Blocked on stages 4–6                                                                       |

### Immediate next tasks

1. Write up the five-model ladder from the 2026-12-05 re-runs (08 0.0918 · 07.6 0.0964 · 08.1 0.0984 · 09 0.1009 · 07.5 0.1128 test masked L1), and add a second seed before treating differences below ~0.003 L1 as real.
2. Refresh the two stale inference records: point 08.5 at `best_checkpoint.pt` (it currently scores the superseded 62-epoch `best_conditioned_unet.pt` and trips its own guard) and re-run 09.5 after the 09 retrain. Re-run Notebook 09's last two sections too, since its saved outputs stop at the fixed device error.
3. Start the full download (`python src/scripts/download_fivek_full.py`). This is the only remaining input gate.
4. Re-run Notebook 03 against the full file inventory and audit eligible counts per expert.
5. Update Notebook 04 paths and validate the 1024/1536 maximum-dimension 16-bit storage policy on the pilot before preprocessing 5,000 sources at full resolution.
6. Re-run Notebooks 05 and 08 against the full preprocessed manifest, keeping source-level splits intact and normalization fitted on training rows only.
7. Only then run the full-scale comparison (08 vs 07.5, and 09 if still of interest) on the real 3,500 / 500 / 1,000 split.

### Deferred extensions

- Full-resolution tiled inference with seam-safe blending (the current path resizes to `maximum_image_dimension`).
- A broader control schema (Highlights, Whites, Blacks, curves, local masks) — only after an explicit audit justifies each field and the conditioning baseline is understood.
- Scene-metadata conditioning as a separate ablation, not a default input.

**Current milestone:** implement the image-only baseline, then clear the full-download and storage-policy gates so the same experiment can be repeated at 5,000-source scale.
