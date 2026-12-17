# AGENTS.md — FiveK Color-Grading Assistant

**Project status:** GO; modular data, training, inference, preprocessing, and UI foundations exist. Pilot conditioning, notebook migration, full record-level metadata, and generalization validation remain incomplete.  
**Last reconciled:** 2026-12-10  
**Primary project:** Expert- and Develop-preference-conditioned photographic enhancement using MIT-Adobe FiveK.

This file is the working design and implementation contract for anyone (including an AI coding assistant) modifying this project. Read the existing notebooks and modules before proposing or implementing changes.

---

## 1. Project direction

Build a photo-enhancement system that accepts:

1. an input photograph;
2. a numerical vector of Lightroom Develop/editing preferences; and
3. a categorical expert profile identifying one of the five FiveK expert-edit distributions (A–E);

and generates an edited photograph that reflects the requested Develop values and selected expert profile while responding to the content of the image.

The system is **not** intended to be a chatbot, a natural-language photo critic, or merely a collection of fixed filters/presets. The central technical idea is a learned, conditional image-to-image model.

### 1.1 Working model definition

The working model is:

$\hat{Y} = f_\theta(X, P, E)$

where:

- $X$ is a consistently developed RGB rendering of the original photograph;
- $P$ is the seven-value numerical vector describing the requested Develop/editing settings;
- $E$ is the categorical expert identity (A, B, C, D, or E);
- $f_\theta$ is the trained image-enhancement network; and
- $\hat{Y}$ is the model-generated edited RGB image.

For a training example, the target image is $Y$, the corresponding expert-edited TIFF. The model is trained to make $\hat{Y}$ resemble $Y$ while receiving both the matching Develop settings and the identity of the expert whose rendition is the target.

The model does **not** infer the Develop preferences from the photograph. Both conditions are explicit inputs. They have different roles:

- **Image content, $X$:** tells the network what is present in the photograph and where it is. This gives the model spatial context for applying an edit.
- **Develop preferences, $P$:** describe the numerical global Develop controls requested for the output.
- **Expert identity, $E$:** selects one of the five expert-conditioned rendition profiles represented in the training data. It is categorical, not continuous or ordinal. It is not a substitute for the Develop vector.

The working hypothesis is that the network can learn to apply requested adjustments differently depending on image content, Develop values, and the selected expert profile. For example, a requested exposure or shadow change may have different spatial consequences in a bright sky than in a face or reflective object. This is a hypothesis to evaluate, not a result that may be assumed in advance.

### 1.2 Working dataset/model direction

- **Dataset:** MIT-Adobe FiveK.
- **Model input image:** RGB rendering developed consistently from an original FiveK DNG.
- **Numeric condition:** the seven selected Develop parameters extracted from the Lightroom/Camera Raw record corresponding to one expert edit.
- **Categorical condition:** expert identity A–E for the corresponding rendition.
- **Training target:** the matching expert-edited TIFF (A, B, C, D, or E).
- **Initial architecture:** a compact conditional U-Net.
- **Numeric condition encoder:** an MLP that maps the seven-value parameter vector into a learned embedding.
- **Expert condition encoder:** a learned embedding for the five expert IDs.
- **Condition fusion/injection:** combine the numeric and expert embeddings, then inject the joint condition into one or more U-Net feature stages. FiLM-style modulation is the preferred initial implementation candidate.
- **Baseline:** retain an image-only U-Net that receives $X$ but neither $P$ nor $E$, to test whether conditioning improves the result.

The initial implementation should make the model accept all three inputs: image, preferences, and expert ID. A later user interface may expose the expert identity as an expert/profile selector; it must not silently infer or omit this input.

A conventional/global image-adjustment baseline may also be useful, provided it can be implemented fairly and reproducibly.

The project direction is approved. The pilot image pipeline and image-only model sanity check have been exercised, but the complete preference- and expert-conditioned training pipeline is not yet validated. The full catalog survey establishes aggregate settings availability; it does not by itself provide a complete per-rendition preference manifest.

### 1.3 Meaning of the conditions

The base design treats $P$ as a vector of **absolute/final Develop control values** recorded for the intended edit. During training, $P_{i,e}$ is taken from expert $e$'s Lightroom edit of image $i$. During inference, the user-supplied vector must follow the same feature definitions, units, ordering, missing-value policy, and normalization.

Do not casually switch between these different meanings:

- **Final/absolute Develop values:** the values of the Lightroom controls for the intended edit.
- **Relative edit amounts:** instructions such as “increase exposure by 0.5 from the current state.”
- **Named or semantic preferences:** labels such as “warm,” “cinematic,” or “soft.”

The current training labels are Lightroom Develop settings, not arbitrary natural-language instructions or relative deltas. Therefore, the initial inference contract should use direct numerical controls that map to the training schema. A future UI may translate a high-level preference into a numerical vector, but that translation is a separate component and must be defined and evaluated. Do not claim that the network understands a word like “cinematic” unless such a condition is explicitly represented in its inputs and supported by training data.

The expert ID $E$ identifies the target expert profile represented by the training rendition. It must be explicitly supplied during training and inference. It does not replace $P$, and it must not be encoded as a numeric slider or treated as an ordered quantity.

The values in $P$ should not automatically be interpreted as adjustments relative to the rawpy rendering. The rawpy DNG rendering and Lightroom's Develop pipeline are not guaranteed to share the same zero point or rendering defaults. Document this distinction.

### 1.4 Initial seven-control schema

The initial compact numeric preference vector is fixed to these seven fields, in this exact order:

1. `Exposure`
2. `Contrast`
3. `Temperature`
4. `Tint`
5. `Shadows`
6. `Vibrance`
7. `Saturation`

Corresponding manifest/tensor order:

```python
PREFERENCE_COLUMNS = [
    "pref_exposure",
    "pref_contrast",
    "pref_temperature",
    "pref_tint",
    "pref_shadows",
    "pref_vibrance",
    "pref_saturation",
]
```

This is the initial implementation schema based on the full-catalog survey, not a claim that these seven fields capture every creative decision in an expert TIFF. The schema and order must be versioned and saved with the model checkpoint.

Highlights, Whites, and Blacks are not part of the initial seven-value vector because the survey did not establish numeric coverage under the expected keys. `HighlightRecovery_legacy` was observed, but it is a legacy property and must not be silently relabeled as the modern Highlights control. These fields may be reconsidered only through a separate, evidence-based schema revision.

Keep the full extracted settings dictionaries for traceability. Do not silently replace missing or non-numeric values in the seven required fields with zero. A record is eligible for the initial conditioned dataset only when all seven values are present, numeric, and finite, in addition to having a valid active settings record and matching image pair.

## 2. Dataset provenance and directory policy

### 2.1 The two FiveK sources have different jobs

There are two resources involved, but they do **not** need to be treated as two full image datasets.

#### A. Original FiveK archive: retain the Lightroom catalog, not a duplicate DNG collection

The original archive downloaded separately contains the original DNG photographs, the Lightroom catalog (`fivek.lrcat`), and preview data. The catalog was inspected through read-only SQLite access.

The automatic `MITAboveFiveK` utility download already downloads the DNG files for the requested split, as well as the selected expert TIFFs. Therefore:

- Use the utility-managed download as the working source for DNGs and expert TIFFs.
- Extract and retain `fivek.lrcat` from the original archive because it is needed to retrieve the Lightroom Develop settings and expert-collection mappings.
- Do not extract and retain a second full copy of all original DNGs merely because they are also present in the original archive.
- The Lightroom preview cache (`fivek Previews.lrdata`) is not required for the planned model training pipeline. Do not treat previews as substitutes for original images or expert TIFFs.
- Preserve any catalog companion data supplied alongside the catalog if present (for example, a `.lrcat-data` directory). Do not assume such a companion exists; inspect the archive.
- Keep the original archive intact until the catalog and required metadata extraction have been validated. Do not delete it prematurely.

The catalog may contain references to image files stored elsewhere. The catalog's Develop/XMP metadata is the reason we retain it; the utility-managed download supplies the DNG/TIFF image files used by the model.

Previously observed original archive layout (the exact local path may differ):

```text
fivek_dataset/
└── fivek_dataset/
    └── raw_photos/
        ├── HQa1to700/
        ├── HQa701to1400/
        ├── HQa1400to2100/
        ├── HQa2101to2800/
        ├── HQa2801to3500/
        ├── HQa3501to4200/
        ├── HQa4201to5000/
        ├── fivek.lrcat
        └── fivek Previews.lrdata/
```

The path above is historical workspace context, not a hard-coded requirement. Use configuration for actual local paths.

#### B. Utility-managed dataset: the working source for DNGs and TIFFs

The user cloned the community utility into:

```text
third_party/fivek_utils/
```

Repository:

https://github.com/yuukicammy/mit-adobe-fivek-dataset

The project script imports `MITAboveFiveK` and downloads the requested split and experts. The pilot command used was:

```python
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UTILITY_DIR = PROJECT_ROOT / "third_party" / "fivek_utils"
sys.path.insert(0, str(UTILITY_DIR))

from dataset.fivek import MITAboveFiveK


def main():
    data_root = PROJECT_ROOT / "data" / "fivek_pilot"

    dataset = MITAboveFiveK(
        root=str(data_root),
        split="debug",
        download=True,
        experts=["a", "b", "c", "d", "e"],
        download_workers=2,
    )

    print("Number of original photographs:", len(dataset))
    sample = dataset[0]
    print(sample["basename"])
    print(sample["categories"])
    print(sample["camera"])
    print(sample["files"]["dng"])
    print(sample["files"]["tiff16"])


if __name__ == "__main__":
    main()
```

The pilot downloader created/populated this layout:

```text
data/fivek_pilot/MITAboveFiveK/
├── raw/
│   └── ... DNG files ...
├── processed/
│   ├── tiff16_a/
│   ├── tiff16_b/
│   ├── tiff16_c/
│   ├── tiff16_d/
│   └── tiff16_e/
├── training.json
├── validation.json
├── testing.json
└── debugging.json
```

This `MITAboveFiveK/` layout is created by the cloned utility. It is not the native layout of the separately downloaded original archive.

**Important:** the previous run used `split="debug"`. It downloaded only the nine-image pilot, not the complete 5,000-image dataset. The utility's split metadata should be used to obtain the full training, validation, and testing partitions when the pilot gates pass. Confirm actual counts and paths from the installed utility and its JSON files before launching a large download.

### 2.2 Recommended project data layout

Keep the catalog separate from the utility-managed image datasets. Avoid maintaining a redundant full copy of the original DNG archive.

```text
color-grade/
│
├── data/
│   ├── catalog/
│   │   ├── fivek.lrcat
│   │   └── ... catalog companion data, only if supplied ...
│   │
│   ├── fivek_pilot/
│   │   └── MITAboveFiveK/
│   │       ├── raw/
│   │       ├── processed/
│   │       │   ├── tiff16_a/
│   │       │   ├── tiff16_b/
│   │       │   ├── tiff16_c/
│   │       │   ├── tiff16_d/
│   │       │   └── tiff16_e/
│   │       ├── training.json
│   │       ├── validation.json
│   │       ├── testing.json
│   │       └── debugging.json
│   │
│   ├── fivek_full/
│   │   └── MITAboveFiveK/
│   │       ├── raw/
│   │       ├── processed/
│   │       │   ├── tiff16_a/
│   │       │   ├── tiff16_b/
│   │       │   ├── tiff16_c/
│   │       │   ├── tiff16_d/
│   │       │   └── tiff16_e/
│   │       └── ... full split metadata ...
│   │
│   ├── metadata/
│   │   ├── catalog_exports/
│   │   │   ├── expert_membership.csv
│   │   │   └── extracted_settings.jsonl
│   │   ├── control_schema/
│   │   │   ├── develop_controls.json
│   │   │   └── normalization.json
│   │   └── manifests/
│   │       ├── pilot_manifest.csv
│   │       └── full_manifest.csv
│   │
│   ├── interim/
│   │   ├── input_rgb/
│   │   ├── target_common_color/
│   │   └── alignment/
│   │
│   └── processed/
│       ├── train/
│       ├── validation/
│       └── test/
│
├── third_party/
│   └── fivek_utils/
├── src/
├── scripts/
├── configs/
├── notebooks/
├── experiments/
└── tests/
```

The directory names are recommendations. If the existing repository already uses a different equivalent layout, preserve it unless there is a concrete reason to migrate. Configure paths rather than hard-coding machine-specific locations.

`data/interim/` and `data/processed/` are for derived data created by this project. They must be reproducible from the utility-managed source images, catalog exports, and documented preprocessing configuration. The `processed/` directory may contain cached crops/tensors if useful; it is not mandatory to duplicate every transformed image if an on-the-fly Dataset pipeline is more practical.

Do not commit the original archive, DNGs, TIFFs, catalog, large derived data, or experiment checkpoints to Git. Use `.gitignore` and local configuration. The `third_party/fivek_utils` code is distinct from the downloaded dataset; do not modify vendored utility code without a specific reason.

### 2.3 Pilot inventory and full-dataset scale

The current pilot inventory is:

- 9 original DNGs;
- 9 scene/camera metadata records exposed through the utility's sample interface;
- 45 expert TIFFs (9 photographs × 5 experts).

The full dataset has 5,000 source photographs and five expert renditions per photograph, so it can provide up to 25,000 expert-conditioned training records, assuming the catalog mapping and settings extraction are valid for all five experts and all source images.

Use the utility's sample records (`basename`, `files.dng`, `files.tiff16`, `categories`, `camera`) where practical. Do not recreate its download logic or manually reorganize the pilot without a demonstrated need.

---

## 3. Definition of one dataset example

One original photograph can contribute up to five expert-conditioned examples.

For original photograph $i$ and expert $e$:

- $X_i$: the one consistently developed RGB rendering of the original DNG;
- $P_{i,e}$: the seven-value Develop parameter vector for expert $e$'s edit of photograph $i$;
- $E_e$: the categorical identity of expert $e$ (A–E);
- $Y_{i,e}$: the corresponding expert-edited TIFF.

The training record is:

$$(X_i, P_{i,e}, E_e, Y_{i,e})$$

Example file relationship:

```text
raw/a1384-dvf_095.dng
processed/tiff16_a/a1384-dvf_095.tif
processed/tiff16_b/a1384-dvf_095.tif
processed/tiff16_c/a1384-dvf_095.tif
processed/tiff16_d/a1384-dvf_095.tif
processed/tiff16_e/a1384-dvf_095.tif
```

This produces up to five possible records:

```text
(X_i, P_i,A, A, Y_i,A)
(X_i, P_i,B, B, Y_i,B)
(X_i, P_i,C, C, Y_i,C)
(X_i, P_i,D, D, Y_i,D)
(X_i, P_i,E, E, Y_i,E)
```

These are five separate expert-conditioned examples sharing the same original input. They are **not** five pairings between experts, and they are not five independent source photographs.

A valid conditioned record requires all four components to correspond:

1. the correct original DNG;
2. the active Lightroom settings for the selected expert's edit of that exact original;
3. the expert identity associated with that catalog collection; and
4. the TIFF from that same expert for that exact original.

The manifest should preserve all expected records, including records that fail one of these checks. Eligibility is a separate flag. A record enters the conditioned Dataset only when the DNG/TIFF pair exists, the active settings block is valid, and all seven numeric preferences are present and finite.

Keep all five expert categories A–E. Do not discard an entire expert because some individual catalog records are missing settings. The expert ID mapping is fixed as:

```python
EXPERT_TO_ID = {
    "A": 0,
    "B": 1,
    "C": 2,
    "D": 3,
    "E": 4,
}
```

All renditions of one source photograph must remain in the same train/validation/test partition, regardless of expert ID.

## 4. Lightroom catalog and Develop-settings rules

The Lightroom catalog is a separate metadata source. The utility-managed image download does not replace it.

### 4.1 Established catalog findings

The following were observed in the catalog inspection:

- `Adobe_images`: 60,000 image/version records.
- `Adobe_AdditionalMetadata`: 60,000 XMP metadata records.
- `AgLibraryFile`: 5,000 source-file records.
- `AgLibraryCollectionImage` provides collection membership.
- Five expert collections A–E were identified; each was observed with 5,000 members and 5,000 distinct source files.
- A source photograph has multiple Lightroom image records/virtual copies.
- `copyName` values such as `Copy 2` or `Copy 6` are **not global expert labels**.

These counts and relationships describe the inspected catalog. Recheck the catalog schema if using a different catalog file or version.

### 4.2 Expert mapping rule

Use the actual A–E expert collection membership through `AgLibraryCollectionImage` to identify which Lightroom image record belongs to each expert. Join that membership to the appropriate Lightroom image/source-file record and then to its XMP metadata.

Do **not** infer the expert from `copyName` alone.

For the sample source `a0067-kme_213.dng`, the inspected mapping was:

| Expert | Catalog image ID | Copy name       |
| ------ | ---------------: | --------------- |
| A      |              293 | Copy 6          |
| B      |              205 | Copy 3          |
| C      |              171 | Copy 2          |
| D      |               93 | Original / null |
| E      |              231 | Copy 4          |

This is evidence for that sample and the catalog collection structure. Do not silently assume that the pilot's 45 catalog mappings have all been exported and checked; that remains a validation task.

### 4.3 XMP extraction rule

- Develop controls are in Adobe Camera Raw Settings (`crs`) metadata, not ordinary EXIF capture properties.
- EXIF `ExposureTime` and `ExposureBiasValue` are camera-capture metadata, not the Lightroom Exposure slider.
- The sample extraction inspected RDF descriptions and selected the description containing `HasSettings=True`.
- For the five sample expert records of `a0067-kme_213`, the selected settings blocks each contained 74 Camera Raw Settings properties.
- This extraction was verified on that five-record sample, not on all 45 pilot records.

Use namespace-aware XML parsing. Inspect the selected RDF description and its context. Do not collect every matching `crs:` property occurrence across the entire XMP payload, because repeated descriptions, history, defaults, or unrelated metadata can be mixed together.

Keep the full extracted settings dictionaries for traceability. Create a separate, explicitly selected and normalized subset for the model's user-facing control vector.

### 4.4 Scope of extraction

Validate all nine pilot photographs first. Once the pilot extraction and matching logic pass, scale the extraction to the **25,000 expert collection members** relevant to the five expert renditions—not indiscriminately to all 60,000 Lightroom image/version records. Preserve the ability to identify unmatched, duplicated, missing, or ambiguous records.

### 4.5 Control schema and normalization

The model must receive a fixed-length vector with a documented and stable feature order. The schema should record at least:

- feature name and source XMP key;
- semantic meaning;
- numeric unit/range or categorical values;
- handling of absent/default values;
- categorical encoding, if applicable;
- normalization transformation;
- feature order and schema version.

Rules:

1. A missing XMP field is not automatically equivalent to numeric zero. Determine whether omission means a Lightroom default, an unavailable value, or an extraction problem.
2. Treat categorical settings (such as a white-balance mode or camera profile) as categorical features, not arbitrary numeric slider values.
3. Do not flatten complex properties such as tone curves or local-adjustment structures into arbitrary numbers without a deliberate representation.
4. Fit numeric normalization statistics on the training partition only. Reuse the saved transformation for validation, test, and inference.
5. Keep raw extracted values and normalized model values separate.
6. Save the parameter order and normalization metadata with each model checkpoint. A checkpoint without its compatible control schema is incomplete for inference.
7. Do not silently clamp unusual user values to the training range. Detect and report out-of-range values; any clipping policy must be explicit and evaluated.

The initial model must use the seven-control schema fixed in Section 1.4. Lightroom edits may include additional settings such as tone curves, HSL/color-mixer adjustments, color grading, clarity/texture/dehaze, sharpening, noise reduction, lens corrections, transforms, crops, or local masks. Keep these outside the initial vector unless a later schema revision is justified by an explicit audit and implemented consistently across training and inference.

### 4.6 Catalog safety

- Open `fivek.lrcat` read-only for inspection (SQLite read-only mode).
- Never modify, migrate, or overwrite the user's original Lightroom catalog.
- Do not run an indiscriminate extraction over all 60,000 image/version records merely for completeness. Validate the nine pilot source images first; then extract the expert records identified through the five A–E collections.
- Export extracted metadata into project-owned files under `data/metadata/`; do not write derived metadata back into the catalog.

### 4.7 Full-catalog active-settings survey (Notebook 02B)

The full-catalog survey was completed for the five A–E expert collections:

- Expected expert renditions: **25,000** (5,000 per expert).
- Records with a valid active settings block (`HasSettings=True`): **24,204** (96.816%).
- Records without a valid active settings block: **796**.
- Expert A: 4,276 valid / 5,000 (724 missing or unusable).
- Expert B: 5,000 valid / 5,000.
- Expert C: 5,000 valid / 5,000.
- Expert D: 4,928 valid / 5,000 (72 missing or unusable).
- Expert E: 5,000 valid / 5,000.

Do **not** exclude Experts A or D wholesale. Retain all five expert identities and exclude only individual renditions that fail the sample-level eligibility checks.

The seven-control audit found that Exposure, Contrast, Shadows, Vibrance, and Saturation had numeric values in the active records surveyed. Temperature and Tint each had a small number of missing or non-numeric values (three per expert in the reported audit). Expert A also had one missing Vibrance value and one missing Saturation value. These aggregate counts do not establish the final eligible-record count because missing values may overlap with records lacking active settings. Compute eligibility from individual rows and report overlap explicitly.

The survey did not find numeric coverage under the expected keys for Highlights, Whites, or Blacks. The legacy `HighlightRecovery_legacy` property was present, but it is not equivalent by definition to the modern Highlights slider and is excluded from the initial schema.

**Important scope distinction:** Notebook 02B is an aggregate catalog survey. Its summary statistics do not constitute an exported, joined, record-level settings manifest for all 25,000 renditions. Full FiveK conditioned training still requires record-level expert mapping and extraction of each rendition's seven values, joined to its exact DNG/TIFF pair.

For the nine-image pilot, the active-settings audit found 43 of 45 expert records with a valid active block. Two Expert A records lacked a `HasSettings=True` block. Nested `SavedSettings/Parameters` content was observed for those records but was not treated as active Develop settings. The corresponding TIFF files existed, illustrating that TIFF availability and active-settings availability are separate checks.

---

## 5. Image rendering, geometry, and color contract

### 5.1 RAW development

A DNG is RAW sensor data, not an ordinary RGB training tensor. It must be rendered consistently before entering the U-Net.

Previous diagnostics used more than one rawpy configuration. In particular, the feature-alignment report used an 8-bit sRGB rendering with `use_camera_wb=True` and `no_auto_bright=True`, and the TIFF loader converted embedded TIFF ICC profiles to sRGB for feature matching.

Those were diagnostic settings. They are **not yet the final training preprocessing contract**.

Record all rawpy options explicitly in any final preprocessing implementation. Avoid silently changing white balance, output color space, gamma/transfer function, bit depth, auto-brightness, demosaicing, or other rendering options between samples.

For each source DNG, produce one deterministic input rendering $X_i$. Reuse that same input rendering for all five expert examples from the same source photograph. Do not independently render five different inputs for experts A–E.

### 5.2 TIFF characteristics observed in the pilot

The pilot inspection reported that the 45 expert TIFFs are:

- 16-bit-per-channel (`uint16`) RGB;
- three-channel RGB images;
- carrying embedded ICC profiles identified as ROMM / Reference Output Medium Metric (ProPhoto RGB family).

Read and honor the embedded ICC profile when converting TIFFs for display or training. Do not assume that a TIFF is sRGB merely because an image library can open it.

### 5.3 Common color representation

The input RGB rendering and target TIFF must be represented in one documented common color space/encoding before computing pixel losses. The final choice is not yet locked.

Before training:

1. choose a common working color space and transfer encoding;
2. convert each target TIFF using its embedded ICC profile;
3. define and document the fixed rawpy DNG rendering pipeline;
4. inspect representative input and target values and visual results;
5. define numeric scaling for the model tensors (for example, conversion to floating-point values in a known range);
6. keep display-preview conversion separate from model-training conversion.

Do not assume that setting `output_color=ProPhoto` by itself guarantees the same encoding as an embedded TIFF profile. Color space and transfer curve/gamma are separate concerns. Do not silently discard the TIFF's profile or reduce the data to 8-bit before deciding whether that loses useful information.

### 5.4 Geometry and alignment findings

Previous pilot diagnostics established:

- The 9 DNGs were developed to RGB images.
- The 45 TIFFs were matched to DNGs by basename.
- All 45 DNG/TIFF pairs have different stored/display dimensions in the current report; the TIFF is smaller in each listed dimension.
- Two comparison JPGs (`a1384-dvf_095` and `a1525-jmac_MG_0646`) were visually inspected. The scenes and compositions appear corresponding, with no obvious large displacement or rotation.
- The latest SIFT + RANSAC report (`alignment_report.csv`) returned `STRONG_MATCH` for all 45 pairs.

Latest alignment report summary:

| Metric                     |               Result across 45 pairs |
| -------------------------- | -----------------------------------: |
| `STRONG_MATCH` assessments |                              45 / 45 |
| Inlier ratio               |    0.7565–0.9967 (mean about 0.9524) |
| Median reprojection error  | 0.162–0.595 px (mean about 0.334 px) |
| Estimated scale            |                    0.999835–1.000467 |
| Estimated rotation         |                 -0.0394° to +0.0129° |

This is strong evidence that each source render and TIFF contain corresponding spatial content and that the differences are consistent with small crop offsets. It is **not** proof of exact pixel-grid alignment or proof of the exact crop origin. The `STRONG_MATCH` label is the diagnostic script's heuristic classification, not a ground-truth label.

The estimated translations often broadly track half the width/height differences, consistent with a mostly centered crop. Some estimates differ from the ideal half-difference by roughly a pixel or more. Therefore:

- do not claim exact centered cropping has been proven;
- do not blindly center-crop or warp all images;
- verify exact crop offsets and residual alignment on representative images and across all 45 pairs before writing the final pair-preprocessing routine.

A spatial transform applied to the input must be applied consistently to the corresponding target. If a validated mapping requires resampling or a crop, document the transformation and its interpolation method. Avoid unnecessary warping that may introduce blur or alter the target.

### 5.5 Geometry and color are separate

Even if two images align spatially, their pixel values will differ because the DNG rendering and expert TIFF were produced by different development/rendering pipelines. The expert edits are supposed to differ from the input. The goal is not to make the input look identical to the target; it is to establish a consistent, documented color representation in which the model can learn the expert transformation.

Do not use a color-matching operation that removes the very editing differences the model is intended to learn.

---

## 6. Training design and end-to-end workflow

This section defines the intended learning problem. It describes the target behavior and implementation constraints, while leaving implementation hyperparameters open to measured experiments.

### 6.1 What training is supposed to teach the model

Training teaches the network the relationship between:

- the appearance and spatial content of a photograph, represented by $X_i$;
- the chosen Develop values, represented by $P_{i,e}$;
- the selected expert profile, represented by $E_e$; and
- the corresponding expert result, represented by $Y_{i,e}$.

The model is not trained to classify photographs, predict which expert edited an image, or predict Develop values from the image. It is trained as a conditional renderer/transformer: given an image, a requested seven-value settings vector, and an expert ID, produce an edited image resembling the target associated with that specific record.

For every valid training record:

$$\hat{Y}_{i,e} = f_\theta(X_i, P_{i,e}, E_e)$$

The model parameters $\theta$ are learned by comparing $\hat{Y}_{i,e}$ with the matching target $Y_{i,e}$.

### 6.2 Training-data construction

The training pipeline must build records in this order:

1. **Enumerate source images and expert TIFFs.** Read the utility-managed split records and file paths. Use the DNG basename and the expert-specific TIFF path; do not infer paths by fragile string substitutions if the utility already provides them.
2. **Resolve expert identity in the catalog.** For each source photo, use A–E collection membership to locate the corresponding Lightroom image record.
3. **Extract the active Develop settings.** Parse the selected XMP settings block containing `HasSettings=True`, preserving the full raw settings and extraction provenance.
4. **Construct the seven-value control vector.** Extract the approved fields in the exact order in Section 1.4. Validate that each value is numeric and finite. Retain records with missing values in the manifest but mark them ineligible for conditioned training; never fill them with zero without an explicitly justified schema rule.
5. **Attach expert identity.** Encode the expert label using `EXPERT_TO_ID`; do not infer it from `copyName`.
6. **Render the DNG once.** Apply the fixed rawpy configuration to create $X_i$. The same rendered $X_i$ is reused for all expert examples of that source image.
7. **Load and convert the expert TIFF.** Read its embedded ICC profile and convert it into the same common color representation used for $X_i$ and the model target.
8. **Apply the validated geometric mapping.** Align/crop/resize the input and target consistently under the documented pair-preprocessing rule.
9. **Write or expose a manifest record.** Store the source basename, split, expert, DNG path, TIFF path, catalog image ID, XMP/settings identifier, raw Develop settings, seven raw preference values, eligibility flags, preprocessing version, and control-schema version.
10. **Create the training sample.** Return the input image tensor, seven-value condition vector, expert ID, target tensor, and optional mask/identifiers/diagnostic metadata.

Do not regard a record as trainable merely because a DNG and TIFF share a basename. The matching expert settings record and a complete seven-value vector are also required for the initial conditioned model.

### 6.3 Dataset and split behavior

The full FiveK dataset has five expert renditions per source image. All five records from one source photograph must remain in the same partition:

- if source image $i$ is in training, all its eligible expert variants are training records;
- if source image $i$ is in validation, all its eligible expert variants are validation records;
- if source image $i$ is in test, all its eligible expert variants are test records.

Never split individual expert renditions independently. Otherwise, the same source photograph could appear in training and test with a different expert target, causing source-image leakage and an overly optimistic evaluation.

The utility's split definitions should be the starting point. The observed split counts were 3,500 training, 500 validation, and 1,000 testing photographs, with a nine-image debug subset. Verify the actual downloaded JSON files before relying on those counts.

The debug/pilot split is for pipeline validation, not credible model evaluation. Do not use the nine pilot images as a final held-out test set if they are part of the utility's debug/sample workflow and do not assume they are independent of the standard split files.

### 6.4 Input and target tensors

After the preprocessing contract is finalized:

- image input $X$: floating-point tensor with three color channels, in the documented channel order, color representation, and numeric range;
- preferences $P$: fixed-length float32 tensor of shape `[7]`, using the documented order and training-fitted normalization;
- expert identity $E$: integer/long ID in `[0, 4]`, using the A–E mapping;
- target $Y$: floating-point tensor with three color channels in the exact same color representation, spatial dimensions, channel order, and numeric range as $X$;
- validity mask: optional tensor identifying spatial pixels that are valid for the paired reconstruction loss.

The training pipeline must fail loudly or quarantine a sample when it encounters an invalid channel count, incompatible dimensions, invalid profile, missing required settings, NaN/Inf values, invalid expert ID, or a manifest mismatch. Do not silently skip data-quality problems without recording them.

### 6.5 Initial conditional U-Net concept

The initial architecture is a compact U-Net suitable for the available hardware.

The preferred initial architecture has these conceptual parts:

1. **Image encoder:** extracts visual features from $X$ at multiple spatial resolutions.
2. **Preference encoder:** an MLP maps the seven-value $P$ vector into a learned embedding.
3. **Expert embedding:** a learned embedding maps the categorical expert ID $E$ into a learned representation.
4. **Condition fusion:** combine the preference embedding and expert embedding into one joint condition representation.
5. **Condition injection:** inject the joint representation into selected U-Net feature maps. FiLM-style modulation is the preferred first implementation candidate:

   $$F' = \gamma(P,E) \odot F + \beta(P,E)$$

   where $F$ is an image feature map and a conditioning network predicts channel-wise scale and offset values from both conditions.

6. **Image decoder:** reconstructs a three-channel edited image $\hat{Y}$ at the required spatial resolution.

The first implementation should use the simplest cleanly integrated conditioning mechanism that ensures both inputs affect the network. FiLM-style modulation is preferred, but a simpler concatenation/conditioning design is acceptable if justified by the existing U-Net implementation. Keep the model small enough to test on an RTX 4060 with 8 GB VRAM and 32 GB system RAM.

The model must receive the image, seven-value preference vector, and expert ID during both training and inference. Merely storing either condition beside the samples does not satisfy the project direction.

Do not add SegFormer, object detection, semantic segmentation, or other context branches to this first conditioned baseline. Those are deferred until the preference- and expert-conditioned U-Net works.

### 6.6 Initial objective and optimization

Start with a straightforward supervised pixel reconstruction objective, such as mean absolute error (L1):

$$\mathcal{L}_{L1} = \frac{1}{N}\sum_{p=1}^{N} |\hat{Y}_p-Y_p|$$

where the sum is over valid output pixels/channels in a batch.

L1 is an initial baseline, not a claim that pixel loss fully measures photographic quality. Later experiments may add a perceptual, structural, or color-related term, but additions must be motivated and evaluated rather than accumulated without justification. If a combined loss is used, document its terms and weights.

Compute reconstruction loss only over spatially corresponding valid pixels. Do not train across unverified crop offsets. Log training and validation losses separately. Use the validation set for model selection and hyperparameter decisions; reserve the test set for final evaluation.

### 6.7 Image-only baseline and conditioning ablations

Retain an image-only U-Net baseline:

$$\hat{Y}=g_\phi(X)$$

It receives the same input images and target images but neither the preference vector nor expert ID. Compare it fairly with the intended conditional model:

$$\hat{Y}=f_\theta(X,P,E)$$

The primary comparison asks whether explicit Develop controls and expert identity improve output reconstruction and condition responsiveness beyond what the network learns from image content and the distribution of expert targets alone.

Useful staged ablations, when the data and implementation permit, are:

- image-only: $X$;
- preference-conditioned: $(X,P)$;
- expert-conditioned: $(X,E)$;
- fully conditioned: $(X,P,E)$.

The required first implementation is the fully conditioned model. The staged variants are comparisons, not reasons to delay integrating the three-input model. Use equivalent eligible records, splits, and evaluation conditions wherever possible. Do not claim that conditioning adds value unless the experiments support that conclusion.

Change one major factor at a time where practical so that results remain interpretable.

### 6.8 Practical training on the available hardware

Hardware context: RTX 4060 with 8 GB VRAM and 32 GB system RAM.

- Do not begin with full-resolution, large-batch training.
- Start with controlled resizing or paired patches/crops and a small batch size.
- Measure GPU memory and throughput before increasing patch size, batch size, or channel width.
- Mixed-precision training may be used if numerically stable.
- Gradient accumulation may be used when a larger effective batch is useful but the VRAM limit prevents a larger physical batch.
- Cache deterministic DNG renders and target color conversions after their configuration is finalized; record the preprocessing version so stale caches are not mistaken for current data.
- Use the same geometric augmentation for the input and target. Do not independently transform them.
- Do not apply arbitrary color augmentation to the input or target without considering that it changes the relationship to the conditioning vector and expert edit. Color augmentation can invalidate the supervised condition-target relationship.
- Do not use patches from the same source image across different partitions.
- Save checkpoints, configuration, control schema, normalization values, expert-ID mapping, dataset-manifest version, and random seeds needed to reproduce an experiment.
- Run settings live in `conf/train.yaml` (`experiment` + `hyperparams` blocks, loaded by `colorengarde.training.config.load_experiment_config`). Change hyperparameters there rather than hard-coding them in notebooks; the schema rejects unknown keys.
- Weights & Biases logging is optional and off by default, controlled by `experiment.wandb.enabled`. It logs losses, PSNR, learning rate, timings and an input/target/prediction image panel; the run URL is stored in `experiment_metadata.json` and the checkpoint. `WANDB_BASE_URL` targets a self-hosted instance.

The first conditioned training run should be a small-subset overfitting/pipeline test on a few validated source photographs and their available eligible expert renditions. It must verify the complete forward/loss/backprop path and actual gradient updates in both condition encoders. This is a pipeline and learning-capacity sanity check, not evidence of generalization. Do not start full FiveK training until record-level full-catalog settings and the storage plan are ready.

### 6.9 Evaluation

Evaluate on held-out source photographs. Report quantitative metrics such as L1/MAE, PSNR, or SSIM when appropriate, but do not treat any one metric as a complete measure of aesthetic quality or preference satisfaction. Include visual comparisons and structured checks that changing $P$ or $E$ changes the output.

At minimum, examine:

1. input rendering $X$;
2. target expert TIFF $Y$;
3. generated output $\hat{Y}$;
4. seven preference values $P$;
5. expert ID $E$;
6. image-only baseline output;
7. fully conditioned output.

When testing condition sensitivity, hold the input image fixed and change one or more preference values or the expert ID. Check whether the output responds in a stable and understandable way. These checks establish whether the conditioning path is connected and used; they do not, by themselves, prove that the model has learned meaningful or generalizable expert behavior.

The held-out test results must be produced only after the model and settings have been selected using training/validation data.

## 7. Inference design and user-facing behavior

Inference is the deployment-time use of the trained model. No expert TIFF or catalog lookup should be required for an ordinary user photograph once the model and its control schema are packaged. The user/application must supply both the numerical Develop condition and one supported expert profile ID.

### 7.1 Inference contract

The initial inference contract is:

```text
Input photograph (initially a DNG)
        │
        ▼
Fixed RAW-to-RGB rendering
        │
        ├───────────────────────────────┐
        │                               │
        ▼                               ▼
RGB image X                    User-selected Develop controls
                                        │
                                        ▼
                               Encode/normalize as P
        │
        ├───────────────────────────────┐
        │                               │
        ▼                               ▼
                          User-selected expert profile A–E
                                        │
                                        ▼
                                Encode as expert ID E
        └───────────────┬───────────────┘
                        ▼
              Conditional U-Net fθ(X, P, E)
                        │
                        ▼
              Generated edited image Ŷ
                        │
                        ▼
        Output conversion / export / display
```

The model takes the rendered image, numerical preference vector, and expert ID. It returns an edited image. It does not return a text explanation, a predicted expert identity, or a list of suggested sliders.

### 7.2 Inference steps

1. **Load a compatible model package.** Load model weights, architecture configuration, control-schema version, feature order, categorical/expert encoders, normalization statistics, color/preprocessing configuration, and expected input range.
2. **Read the input photograph.** For the initial scope, use the same supported DNG input path as training. A JPEG or other already-rendered RGB image must not be treated as equivalent without a defined conversion path and domain-generalization evaluation.
3. **Render the input consistently.** Apply the same RAW-to-RGB settings used to create training inputs. A change in camera white balance, gamma, output color space, or rawpy rendering options changes the model input distribution.
4. **Collect the user's editing controls.** Collect the seven direct numerical Develop values using the exact feature definitions and units in Section 1.4.
5. **Collect the expert profile.** Select one of the supported expert IDs A–E. The initial application may expose this as an expert/profile selector or use a documented default, but it must always provide an explicit valid ID to the model.
6. **Encode the conditions.** Apply the saved preference order, missing-value rules, training-fitted normalization, and expert-ID mapping. Do not calculate new normalization statistics from the current user's input.
7. **Check condition validity.** Detect missing required controls, invalid values, invalid expert IDs, and values outside the supported training distribution. Report or handle them using an explicit policy; do not silently reinterpret them.
8. **Run the conditional model.** Compute $\hat{Y}=f_\theta(X,P,E)$.
9. **Convert and export the output.** Convert the model output to the intended display/export color space, preserve appropriate bit depth where supported, and write an accurate color profile. Display conversion must not be confused with the model's internal working representation.

### 7.3 How conditions connect to training labels

During training, $P_{i,e}$ comes from the expert's Lightroom/Camera Raw Develop record and $E_e$ is the identity of the expert collection containing the matching rendition. During inference, $P_{user}$ comes from the user's chosen direct controls and $E_{user}$ is the selected expert profile.

For the model to interpret the conditions consistently:

- The same control must mean the same thing at training and inference.
- Units and numeric ranges must match.
- The feature order and missing-value conventions must match.
- The same normalization must be used.
- Expert IDs must use the same A–E mapping; they are categorical labels, not magnitudes.
- The model must be tested on combinations and ranges representative of the intended user inputs.

The initial implementation should expose direct numerical settings internally. High-level labels such as “warm,” “brighter,” “cinematic,” “soft,” or “vibrant” may later be translated into a numerical Develop vector, but that mapping is not automatically learned from this dataset. It must be designed, documented, and tested separately. Do not pass arbitrary text strings to the U-Net as though they were already valid numerical controls.

### 7.4 Output resolution and large images

The model's training resolution and inference resolution must be compatible. If training uses resized images or patches but the application should process full-resolution photographs, design and validate a full-resolution inference strategy.

Possible strategies include resizing the complete image or tiled/overlapping patch inference. Tiling requires careful handling of borders and blending to avoid seams. Do not promise full-resolution preservation until the strategy is implemented and evaluated.

### 7.5 What inference cannot promise

The model is an approximation learned from FiveK examples. It cannot guarantee:

- an exact reproduction of Lightroom's rendering engine;
- identical results for arbitrary slider combinations never represented in training;
- reliable extrapolation far outside the training settings distribution;
- that a seven-control vector captures every creative decision in an expert TIFF;
- that a named style such as “cinematic” has a unique, objectively correct numerical representation;
- that an expert profile reproduces every decision made by that expert outside the distribution represented in FiveK;
- that it will generalize equally well to all camera models, file formats, lighting conditions, or image genres.

The initial system should be presented as a learned photo-enhancement model guided by numerical Develop preferences and a selected expert profile—not as a drop-in Lightroom replacement.

## 8. Core limitations and interpretation of results

### 8.1 Incomplete conditioning creates ambiguous targets

The expert TIFF may reflect many settings that are not included in the selected seven-value model vector. If the model receives only Exposure, Contrast, Temperature, Tint, Shadows, Vibrance, and Saturation, but the target also reflects an unrepresented tone curve, HSL adjustment, local mask, crop, or other setting, then the input tuple $(X,P,E)$ does not fully specify the target.

Even the same or very similar $(X,P,E)$ may be associated with different-looking outputs because of omitted settings and subjective choices. A model trained with a pixel loss may learn a compromise/average across these targets. This is a data/conditioning limitation, not necessarily an architecture bug.

Mitigations:

- audit which omitted settings vary across expert records;
- expand the control vector only when fields can be represented and validated reliably;
- compare compact and broader control schemas only as a later, justified experiment;
- report ambiguity honestly;
- do not claim the model can control an adjustment that is not represented in its input.

### 8.2 FiveK expert edits are not controlled interventions

The five experts independently edited photographs. The dataset is not a one-slider-at-a-time experiment in which every control was varied while all other controls were held constant.

Therefore, the model learns statistical relationships among image content, the recorded settings, and expert outputs. It does not establish causal effects of individual Lightroom sliders. A correlation between a setting and an output characteristic does not prove that the slider alone caused that characteristic.

### 8.3 Generalization and out-of-distribution settings

The model is trained on a finite distribution of expert settings. Arbitrary combinations of slider values may be rare or absent. Interpolation between familiar combinations may work, but it must be tested; extrapolation beyond observed ranges is especially uncertain.

Track the training distribution of each parameter and important combinations. Mark or warn about unsupported inputs where appropriate. Do not silently imply that every possible slider combination is reliable.

### 8.4 Content-aware behavior must be demonstrated

A convolutional U-Net can use spatial context, but its architecture alone does not prove that edits are meaningfully content-aware. The project must demonstrate this with fair baselines and qualitative/quantitative tests. Avoid unsupported claims such as “the model understands the scene” or “the model edits each object semantically.”

The more defensible claim is that the model learns a spatially varying image transformation conditioned on image features and requested Develop controls, subject to experimental evidence.

### 8.5 Scene metadata is separate from Develop settings

FiveK scene categories (such as subject, light, location, and time) describe the photograph. They are not the expert's requested editing controls.

The photograph itself already contains visual information about its content. Do not add scene metadata to the first model by default. Keep it available for dataset analysis or a later ablation such as $f(X,P,M)$, where $M$ is scene metadata. If metadata is used at inference, the system must have a way to obtain it (user input or a separate predictor). Camera metadata may be useful for preprocessing diagnostics, but it is not a substitute for Develop settings.

---

## 9. Implementation workflow and non-negotiable rules

1. **Read existing notebooks, manifests, modules, and this file before starting work.** Do not assume a separate progress document exists or repeat completed work.
2. **Do not repeat completed work.** Check whether an existing script, artifact, or report already answers the question before creating another one.
3. **Preserve originals.** Never overwrite downloaded DNGs, TIFFs, the original archive, or `fivek.lrcat`. Derived files belong under clearly named project-owned metadata, interim, processed, or output directories.
4. **Use the utility-managed dataset for working DNG/TIFF files.** The original archive is retained for the Lightroom catalog (and any required catalog companion data), not as a second working copy of every DNG.
5. **Keep data provenance explicit.** Record whether a file came from the pilot/full utility download, the catalog, or a project preprocessing step.
6. **Use the utility's basename and file-path records where possible.** Avoid rebuilding its download/pairing functionality.
7. **Do not infer expert identity from virtual-copy names.** Use A–E collection membership.
8. **Do not treat a dimension mismatch as proof of spatial misalignment.** Verify actual correspondence.
9. **Do not apply a crop, warp, resize, or color conversion to training data until its rule is documented and tested.** Diagnostic transformations must not silently become training preprocessing.
10. **Use one explicit preprocessing configuration for all samples.** Log options and output properties; version the configuration.
11. **Keep source-image splits intact.** All five expert renditions for one source must stay in the same train/validation/test partition.
12. **Do not start full model training before the pilot manifest, paired preprocessing, and settings correspondence are validated.**
13. **Condition the actual model on both the seven-value parameter vector and expert identity.** Merely storing either condition beside an image-only model does not satisfy the project direction.
14. **Save the conditioning schema with the checkpoint.** A model checkpoint without its preference feature order, normalization statistics, expert-ID mapping, and preprocessing configuration is not a complete inference artifact.
15. **Do not claim causal slider effects.** FiveK edits are independently authored examples, not controlled interventions.
16. **Do not change the project into a chatbot, preset collection, expert-style-only application, or a different dataset/model direction without discussing the change first.** The agreed initial model uses both the seven numeric Develop controls and expert identity A–E; neither condition replaces the other.
17. **State evidence levels honestly.** Distinguish `verified`, `strongly indicated`, `not yet tested`, and `assumed`. Never promote a diagnostic heuristic into a guarantee.
18. **Explain new code before asking the user to run it.** The user wants to understand the purpose of each stage, not blindly execute scripts.
19. **Do not assume the model can process arbitrary input formats.** Keep initial inference to the validated DNG-to-RGB path unless additional formats are explicitly supported and tested.
20. **Keep experiments reproducible.** Record code/config versions, data-manifest version, split, control-schema version, random seed, model settings, and evaluation artifacts.

---

## 10. Current status and next priorities

### 10.1 Current evidence status (reconciled 2026-11-30)

| Area                                      | Current status                                                                                                                                                                                                                                                                                                                                                                   |
| ----------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Project direction                         | GO; the intended model is a U-Net conditioned on the input image, seven Develop preferences, and expert ID A–E.                                                                                                                                                                                                                                                                  |
| Utility download                          | Nine-image `debug` pilot downloaded; 9 DNGs and 45 expert TIFFs (five experts per image). This is a pipeline-debugging subset, not a generalization dataset.                                                                                                                                                                                                                     |
| Original archive/catalog                  | `fivek.lrcat` was inspected read-only. Do not duplicate the original DNG archive for working data.                                                                                                                                                                                                                                                                               |
| Catalog structure                         | 60,000 Lightroom image/version records, 60,000 XMP records, 5,000 source-file records, and five A–E expert collections of 5,000 members each were observed.                                                                                                                                                                                                                      |
| Full-catalog active-settings survey (02B) | 24,204 of 25,000 expected expert renditions had a valid active `HasSettings=True` block (96.816%); 796 did not. A: 4,276 valid; B: 5,000; C: 5,000; D: 4,928; E: 5,000.                                                                                                                                                                                                          |
| Seven-control audit                       | Exposure, Contrast, Shadows, Vibrance, and Saturation had numeric values in the surveyed active records. Temperature and Tint each had three missing/non-numeric values per expert in the reported audit; Expert A also had one missing Vibrance and one missing Saturation value. Final row-level eligibility and overlap must be computed, not inferred from aggregate counts. |
| Full record-level settings                | **Not ready.** Notebook 02B provides aggregate survey statistics, not the complete per-rendition seven-value manifest joined to all DNG/TIFF paths. Full-catalog extraction/join remains required before full training.                                                                                                                                                          |
| Pilot active settings                     | 43/45 pilot expert records had a valid active settings block. Two Expert A records lacked `HasSettings=True`; nested `SavedSettings/Parameters` was not promoted to active settings. Their TIFFs existed, so image-pair availability and settings eligibility must remain separate flags.                                                                                        |
| Expert mapping                            | Catalog collection membership is the required mapping method. The example `a0067-kme_213.dng` was inspected; the pilot manifest still needs to expose and audit its per-record mapping. Never infer expert identity from `copyName`.                                                                                                                                             |
| Pilot DNG/TIFF pairing                    | 45/45 expected pilot image pairs were processed in the latest Notebook 04 run: 9 unique DNG-derived inputs and 45 expert targets.                                                                                                                                                                                                                                                |
| Pilot geometry/masks                      | Notebook 04 produced aligned/cropped pairs and validity masks for the pilot. The reported mean valid-pixel ratio was about 99.29% (minimum about 98.93%). Preserve masks and diagnostics; do not describe this as proof of perfect pixel-level registration.                                                                                                                     |
| Pilot image storage                       | The latest 9-image preprocessing output was about 2.70 GiB. A naive full-dataset extrapolation is extremely large (roughly 1.46 TiB); it is an estimate, not a measured full-dataset requirement. Resolve storage strategy before full preprocessing.                                                                                                                            |
| Notebook 05                               | Image Dataset/DataLoader and source-level grouping exist; package Dataset normalization and expert-ID output exist. Notebook migration and the final conditioned manifest remain incomplete.                                                                                                                                                                                     |
| Notebook 07                               | Image-only U-Net small-subset overfit test succeeded on three images (reported L1: 0.290604 initial, 0.007686 after training; copy-input baseline 0.063818). This shows the image-only pipeline can memorize a tiny subset; it does not establish generalization or conditioned behavior.                                                                                        |
| Notebook 08                               | Rewritten as a thin driver over the package: `validate_manifest` / `validate_source_split`, `PreferenceNormalization`, `FiveKConditionedDataset`, `ConditionedUNet`, `FiveKTrainer`, `evaluate_model`, `save_model_package`. Hyperparameters come from `conf/train.yaml`; W&B logging is available through the trainer. Verified end-to-end on the existing 614 / 158 / 194 pair split with a 2-epoch, 4-batch smoke run (notebook artifacts redirected to a scratch directory). Model quality is unchanged by the migration; this is still not a generalization result. |
| Modular conditioned U-Net                 | Package implementation exists and accepts image `[B,3,H,W]`, preferences `[B,7]`, and expert IDs `[B]`. Trained generalization is not yet established.                                                                                                                                                                                                                           |
| Expert-only variant (Notebook 07.6)       | `ExpertConditionedUNet` (`expert_conditioned_unet`): plain-U-Net backbone plus an `nn.Embedding(5)` that selects a global affine input transform; no preference encoder, no FiLM; +358 parameters (+0.018%) over the plain U-Net. `run_model` dispatches on each class's `conditioning_inputs`, so `(image, expert_ids)` models never receive preferences. Notebook 07.6 and the Gradio "Expert-only baseline" mode exist; smoke-verified, full run pending. |
| Semantic variant (Notebook 09)            | `SemanticConditionedUNet` (frozen SegFormer-B0 ADE20k prior fused into stage 1), registry/package round-trip support. Notebook 09 is now a thin driver over `conf/train_semantic.yaml` + `FiveKTrainer`, matching Notebook 08. Its only recorded semantic-vs-FiLM result (test L1 0.1030 vs 0.0844) came from the notebook's previous local training loop and must be re-measured under the shared trainer before it is quoted. Keep its checkpoint separate from Notebook 08's.                                                                                    |
| Expert-semantic variant (Notebook 08.1)   | `ExpertSemanticConditionedUNet` (`expert_semantic_conditioned_unet`): M1 expert path + the M4 SegFormer branch shared through `SegFormerPriorMixin`, fused at encoder stage 1 only. 1,945,961 trainable parameters (+2,992 over M1, 98,170 below M4); needs `(image, expert_ids)`, no preferences. M4 was refactored onto the shared mixin and verified bit-identical. Smoke-verified; full run pending. |
| SegFormer encoder (Notebook 10, M7) | `SegformerUNetConditioned` (`segformer_unet_conditioned`): frozen SegFormer-B0 replaces the convolutional encoder; conditioned conv decoder, FiLM at bottleneck + four fusion stages; 1,288,355 trainable. Its finest encoder map is `H/4` and there is no full-resolution skip, so detail must be re-synthesised: measured 62.3% (512 crops) / 51% (1024 crops) of the target's gradient energy, vs 89-102% for the conv U-Nets. It matches M3 on masked L1 while looking softer, because L1 does not penalise lost high-frequency structure. |
| SegFormer + detail skip (Notebook 10.1, M7.1) | `SegformerUNetDetailConditioned` (`segformer_unet_detail_conditioned`): M7 plus two unconditioned convolutional detail maps computed from the RGB input, fused at `H/2` and `H`; +6,256 parameters. Recovers detail at the same crop size (89.3% retained at 512 crops), which localises M7's softness to the missing high-resolution path rather than to the transformer encoder. |
| Detail objective (Notebook 10.2, M7.1 @512) | `conf/train_segformer_unet_detail_512_detloss.yaml`: `detail_loss_weight: 0.1` adds `|grad(pred) - grad(target)|` to masked L1 (`training/metrics.masked_gradient_l1`, `training/losses.combined_loss`); `select_metric: combined` makes checkpointing and the LR plateau follow that objective; `patch_size: 512`; `num_workers: 4`. Result (single seed, 194 test pairs, all five packages re-scored on identical 512px centre crops): best detail L1 of the ladder (0.01346) and 91.0% detail retained, at +3.1% relative masked L1 and -0.14 dB PSNR versus M7.1 @256. Crop size and the gradient term changed together, so the two-factor attribution is untested. |
| Inference                                 | Package API and RGB/PIL preprocessing exist. End-to-end validation against a real trained checkpoint remains pending.                                                                                                                                                                                                                                                            |

### 10.2 Immediate next priorities

Do not expand the preparation phase or create more exploratory notebooks. The next implementation milestone is the first working preference- and expert-conditioned U-Net. Work in this order:

1. **Notebook 03 — targeted manifest integration.** Extend the existing manifest to expose the seven numeric preference columns, expert identity/ID, and separate flags for image-pair availability, valid active settings, seven-value completeness, and conditioned-training eligibility. Preserve every manifest row and all five experts. Missing values must remain visible; do not fill them with zero. Produce per-expert and per-control audit counts. For the nine-image pilot, use record-level sources already available; do not use 02B aggregate statistics as substitutes for individual values.
2. **Notebook 05 — conditioned Dataset/DataLoader.** Filter only at Dataset construction using `conditioned_training_eligible`. Return input image, normalized seven-value preference tensor, expert ID, target, and mask where applicable. Fit normalization statistics on the training source-image split only, then reuse them for validation/test/inference. Preserve paired crops/masks and source-level split integrity.
3. **Notebook 07 — conditioned U-Net.** Keep the image-only overfit experiment as a baseline. Add the preference MLP and expert embedding, combine their representations, and inject the condition into the U-Net. Train a small subset containing available eligible renditions from multiple experts. Verify forward pass, finite loss, gradients and parameter updates in both condition paths, and output sensitivity checks for changed preferences and expert IDs.
4. **Resolve pilot blockers only when they prevent this milestone.** If a pilot record lacks an active settings block or any required numeric preference, keep it in the manifest and exclude only that individual rendition from the conditioned subset. Do not discard Experts A or D wholesale.
5. **Plan full-data storage before scaling.** The nine-image preprocessing footprint implies that blindly caching every full-resolution processed image/target may be impractical. Evaluate downsampling, patch-based/on-the-fly processing, compressed storage, or other strategies before downloading/preprocessing all 5,000 source images and 25,000 renditions.
6. **Build the full record-level metadata manifest.** After the conditioned pilot path works, extract/join the per-expert Lightroom records for the full catalog using A–E collection membership, and link each row to the corresponding utility-managed DNG/TIFF files. The 02B aggregate survey is not a substitute for this step.
7. **Scale training only after the data and storage gates pass.** Use the utility's actual train/validation/test split files, keep all expert variants of each source in one split, train on training data, select with validation data, and reserve test data for final evaluation.
8. **Validate inference.** Package model weights, preference schema/order, normalization values, expert-ID mapping, and image preprocessing/color configuration. Verify a new supported DNG can be processed using user-provided preferences and an explicit expert profile without access to the catalog or target TIFFs.

The current decision remains **GO**. The next concrete deliverable is not another audit notebook: it is a small working model that accepts `(image, seven Develop values, expert ID)` and predicts the corresponding expert-edited image. The nine-image pilot can validate this integration, but it cannot establish generalization.
