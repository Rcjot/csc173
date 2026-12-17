# Notebook 02B — Full FiveK Develop-Settings Survey

## Results, summary, and implications for the conditional color-grading model

**Status:** Catalog-side metadata survey completed  
**Input:** `fivek.lrcat` and the A–E expert collection records  
**Image-file requirement:** The full DNG/TIFF dataset was not required for this survey. The optional pilot audit used the nine pilot DNG basenames and separately checked the locally available TIFF paths.

---

## 1. Executive summary

> **Important cohort clarification:** `MISSING_ACTIVE_SETTINGS` is a per-rendition status. It does not invalidate an entire expert. Keep the valid A records (4,276) and valid D records (4,928); filter only the affected rows.


Notebook 02B extended Notebook 02's pilot-level Lightroom Develop-settings extraction to all five FiveK expert collections. It examined **25,000 expert-specific Lightroom image records**: 5,000 records for each of Experts A–E.

Using Notebook 02's strict active-settings rule—exactly one RDF `Description` marked `crs:HasSettings=True`, containing extracted Camera Raw settings—the survey found:

- **24,204 / 25,000** records with valid active Develop settings (**96.816%**).
- **796 / 25,000** records classified as `MISSING_ACTIVE_SETTINGS` (**3.184%**).
- Missing active settings are concentrated in Expert A (724 records) and Expert D (72 records).
- Experts B, C, and E each have 5,000 / 5,000 valid active-settings records.
- The pilot audit reproduced **43 / 45** records with usable catalog-side settings. All 45 pilot records had exactly one corresponding local TIFF in the pilot folders.

The survey supports using a curated Develop vector rather than every property found in XMP. Seven numeric controls remain strong initial candidates: **Exposure, Contrast, Temperature, Tint, Shadows, Vibrance, and Saturation**. `HighlightRecovery` is also present as a numeric legacy property and should remain a separate candidate pending semantic review.

**Corrected working decision:** Retain **all five experts (A–E)**. Exclude only the specific expert-specific Lightroom records that lack a valid active-settings block, plus any additional records whose selected numeric controls are missing/non-numeric if we adopt a complete-preference-vector policy. Expert A has 4,276 valid active-settings records and Expert D has 4,928; neither expert should be dropped as a whole.

---

## 2. Full-catalog active-settings coverage

| Expert | Mapped records | Valid active settings | `MISSING_ACTIVE_SETTINGS` | Valid coverage |
|---|---:|---:|---:|---:|
| A | 5,000 | 4,276 | 724 | 85.52% |
| B | 5,000 | 5,000 | 0 | 100.00% |
| C | 5,000 | 5,000 | 0 | 100.00% |
| D | 5,000 | 4,928 | 72 | 98.56% |
| E | 5,000 | 5,000 | 0 | 100.00% |
| **All A–E** | **25,000** | **24,204** | **796** | **96.816%** |

### Interpretation

The issue is not evenly distributed. Expert A accounts for 724 of the 796 non-valid records (approximately 91.0%); Expert D accounts for the remaining 72. Experts B, C, and E have complete active-settings coverage under the survey's rule.

The status in the summary CSV is specifically `MISSING_ACTIVE_SETTINGS`. It should not be paraphrased as “no XMP exists” or “no Lightroom edit was made.” It means the parser did not identify the required unique active-settings description for that image record.

Notebook 02B's parser can distinguish other conditions (such as missing XMP, ambiguous metadata rows, invalid payloads, ambiguous active descriptions, and empty active descriptions). However, those conditions do not appear as separate categories in the supplied summary CSV; the 796 records in this run are reported under `MISSING_ACTIVE_SETTINGS`.

A nested `SavedSettings` block is diagnostic evidence only. It is not automatically treated as the active Develop state. This preserves the strict interpretation used in Notebook 02 and avoids mistaking a saved preset/settings payload for the settings applied to the image.

---

## 3. Pilot audit: the 43/45 question

| Measurement | Result |
|---|---:|
| Pilot source photographs | 9 |
| Expected source–expert records | 45 |
| Unique catalog mapping + valid active settings | 43 |
| Missing or unusable catalog-side settings | 2 |
| Catalog-side settings coverage | 95.56% |
| Records with exactly one local TIFF | 45 |

### Interpretation

The pilot's two settings failures are **not missing TIFF files**. All 45 source–expert pairs had one corresponding TIFF in the locally available pilot directories, while only 43 had valid catalog-side active settings.

These are separate checks:

- **Catalog/XMP check:** Can the Lightroom image record be mapped to one expert and does it have a uniquely identifiable active Develop-settings block?
- **TIFF check:** Does the expected expert TIFF file exist in the local pilot directory?

The catalog can answer the first question without downloading image pixels. It cannot prove that the TIFF's rendered pixels were produced by the selected XMP record. That would require export/provenance validation and image-level inspection.

---

## 4. Candidate Develop controls

Notebook 02B compared 11 candidate fields. The supplied `catalog_core_control_coverage_by_expert.csv` reports the following numeric coverage and ranges.

### 4.1 Strong initial numeric candidates

| Control | Numeric coverage in valid records | Catalog-observed range | Initial assessment |
|---|---:|---:|---|
| Exposure | 100% for each expert's valid records | -4.00 to +4.00 | Include |
| Contrast | 100% | -50 to +100 | Include |
| Temperature | 99.94% | 2,000 to 50,000 | Include after handling a few missing/non-numeric values |
| Tint | 99.94% | -150 to +150 | Include after handling a few missing/non-numeric values |
| Shadows | 100% | 0 to 100 | Include |
| Vibrance | 100% for B–E; 99.98% for A's valid records | -65 to +100 | Include |
| Saturation | 100% for B–E; 99.98% for A's valid records | -52 to +100 | Include |

The ranges above are observed catalog values, not proposed clipping limits or normalization ranges. Normalization parameters must be computed from the training split only.

Temperature and Tint each have three missing/non-numeric values among the valid active-settings records for every expert (A–E). Vibrance and Saturation each have one such value for Expert A; their coverage is complete for B–E. Across all five experts, Temperature and Tint therefore need a small missing-value policy. Do not silently replace absent values with zero: zero is a meaningful slider setting and is not equivalent to an unknown or omitted property.

### 4.2 Additional candidate: `HighlightRecovery`

`HighlightRecovery_legacy` has numeric values across all valid active-settings records and varies substantially. It is worth retaining as an additional candidate for investigation.

However, it is explicitly a **legacy** Camera Raw control. The survey does not establish that it is semantically interchangeable with the modern `Highlights` slider. Do not rename it to `Highlights` or treat the two as equivalent without separate validation.

### 4.3 Fields not found under the expected names

The survey reports zero numeric records for `Highlights`, `Whites`, and `Blacks` under the candidate property names used in the notebook.

This means those numeric fields were not extracted under those names. It does **not** prove that the experts set the corresponding Lightroom controls to zero. They may be absent, stored under other names, or represented differently in this catalog's XMP.

For the first model, leave these fields out of the preference vector.

---

## 5. Recommended initial conditioning schema

The proposed model mapping is:

\[
(X, P, E) \longrightarrow Y
\]

where:

- `X` is the original RGB photograph;
- `P` is the curated Develop preference vector;
- `E` is the categorical expert identity (A, B, C, D, or E);
- `Y` is the corresponding expert-edited TIFF.

### Proposed fields

**Initial numeric controls:**

1. Exposure
2. Contrast
3. Temperature
4. Tint
5. Shadows
6. Vibrance
7. Saturation

**Categorical condition:**

- Expert identity: A, B, C, D, or E (encoded as a categorical embedding or equivalent representation).

**Not included initially:**

- `Highlights`, `Whites`, and `Blacks` under the current candidate names, because no numeric values were extracted.
- `HighlightRecovery_legacy`, until its meaning and intended role are decided.
- Complex XML properties such as tone-curve structures, until a dedicated representation is designed.

Expert identity should be tested as a condition, not assumed to improve the result. A useful comparison is RGB + Develop vector versus RGB + Develop vector + expert ID. The expert label may capture residual stylistic tendencies, but it could also let the model rely on the label instead of the actual numeric settings.

---

## 6. Recommended expert inclusion decision

### Recommended first conditioned cohort: all five experts, valid records only

| Expert | Catalog records | Valid active settings | Missing active settings | Decision |
|---|---:|---:|---:|---|
| A | 5,000 | 4,276 | 724 | Retain 4,276 valid records |
| B | 5,000 | 5,000 | 0 | Retain all 5,000 |
| C | 5,000 | 5,000 | 0 | Retain all 5,000 |
| D | 5,000 | 4,928 | 72 | Retain 4,928 valid records |
| E | 5,000 | 5,000 | 0 | Retain all 5,000 |
| **All experts** | **25,000** | **24,204** | **796** | **Retain A–E; filter records individually** |

### Correct interpretation

The missing-settings counts apply to **individual expert-specific Lightroom image records/renditions**, not to an expert as a whole. For example, A has 5,000 mapped rendition records; 4,276 have a valid active-settings block and 724 do not. D has 4,928 valid records and 72 without valid active settings. The valid A and D records remain eligible and should be retained.

For the first preference-conditioned dataset, the straightforward policy is to keep records with valid active settings and filter out only records marked `MISSING_ACTIVE_SETTINGS`. This leaves 24,204 catalog records across all five experts before accounting for the few non-numeric values in Temperature and Tint (and the isolated A Vibrance/Saturation cases). The exact number with a fully populated seven-value vector must be calculated from the row-level extracted-settings table because the aggregate CSV does not show whether missing values overlap within the same records.

This does create modest differences in per-expert counts (4,276–5,000), but that is not a reason to throw away two experts. We can report the actual per-expert counts and, if necessary, use a balanced sampler or per-expert loss weighting during training.

**Decision:** retain Experts A, B, C, D, and E. Exclude only the affected rendition rows from the preference-conditioned cohort unless we later implement an explicit missing-value representation.

---

## 7. Do we need Notebook 02C?

A separate Notebook 02C focused on recovering or explaining the 796 records without valid active settings can be **skipped for now** if we accept record-level filtering. We do not need to investigate every missing A/D rendition before building the first conditioned model. The valid records from A and D are retained.

We still need a small row-level completeness check for the seven selected controls. Among records that already have valid active settings, the aggregate report shows three non-numeric Temperature values and three non-numeric Tint values per expert. Expert A also has one non-numeric Vibrance and one non-numeric Saturation value. The aggregate CSV does not show whether these missing values occur in the same rendition records, so it does not establish the exact number of records with a complete seven-value vector.

For the first conditioned prototype, the simplest policy is **complete-case filtering at the rendition level**: include a row only when it has valid active settings and all seven selected controls are numeric. Filter only affected rendition rows, not entire experts. Do not silently convert missing values to zero. A short row-level audit in Notebook 03 or the metadata-preparation step is enough; a separate 02C investigation is not necessary unless we later want to recover those omitted renditions.

---

## 8. Implications for the remaining pipeline

| Notebook / component | Implication |
|---|---|
| Notebook 02 | Retain as the pilot extraction and mapping investigation. |
| Notebook 02B | Completed catalog-wide survey; use these results to define the initial cohort and candidate fields. |
| Notebook 02C | Skip for now; filter specific rendition rows without valid settings rather than investigating/recovering them. |
| Notebook 03 | Build row-level eligibility for all five experts (A–E): require valid active settings and a complete seven-control vector for the first conditioned experiment. |
| Notebook 04 | No image reprocessing is required merely to add preferences. Preserve the existing image outputs; their manifest already carries catalog-derived settings metadata. |
| Notebook 05 | Update the PyTorch Dataset to parse and return the normalized preference vector and expert ID (A–E), rather than an empty `[B, 0]` tensor. |
| Notebook 07 | Add preference conditioning and an expert embedding to the U-Net. Keep the current image-only model as a baseline/ablation, not as the final conditioned architecture. |

Important: The catalog survey does not replace the image dataset. Actual training still requires the original RGB input images and corresponding expert TIFF targets for the retained A–E rendition pairs. The full installer is not needed for another catalog-only metadata survey, but the required DNG and TIFF files must be available before full image-to-image training.

For fair evaluation, split by **source photograph**, not by expert-specific edit record. All five expert edits of one source photograph must remain in the same train/validation/test partition to prevent scene leakage.

---

## 9. Limitations and interpretation cautions

1. **Catalog-side coverage is not image-pair validation.** A valid XMP record does not prove that a particular TIFF export was produced from that exact virtual copy or settings state.
2. **A file-presence check is not pixel provenance.** The pilot's 45/45 TIFF count means the files exist; it does not prove that their pixels exactly correspond to the selected XMP records.
3. **Missing is not zero.** An absent/non-numeric XMP value must not automatically become a zero slider value.
4. **Observed ranges are not normalization bounds.** Calculate scaling statistics using the training partition only.
5. **Missing-settings status is record-level.** Do not exclude Experts A or D wholesale; retain their valid rendition records and filter only affected rows.
6. **The supplied coverage file does not report row-level missingness overlap.** Inspect the detailed extracted-values table to calculate the exact number of A–E records with a complete seven-control vector.
7. **Semantic context is separate.** A future pretrained segmentation/scene-context branch (for example, SegFormer features) can be evaluated as an additional input. It is not required to finalize the initial Develop vector.

---

## 10. Immediate next actions

1. Retain all five experts (A–E); exclude only specific rendition rows without valid active settings.
2. Confirm the seven-control schema; keep `HighlightRecovery_legacy` outside the initial vector pending review.
3. Add a row-level completeness audit for the seven controls and filter only records with missing/non-numeric values.
4. Update Notebook 03's eligibility/manifest integration for the all-expert cohort and selected control schema.
5. Update Notebook 05 to return a real preference tensor and expert ID (A–E).
6. Update Notebook 07 with preference conditioning and an expert embedding; preserve the RGB-only baseline for comparison.
7. Obtain the required DNG and expert TIFF image files for the retained A–E rendition pairs before full training. The full installer is not needed to run another catalog-only metadata survey.

---

## Source files used for this note

- `catalog_xmp_status_summary.csv`
- `catalog_core_control_coverage_by_expert.csv`
- `pilot_catalog_only_settings_summary.csv`
- Notebook 02B's documented extraction rule and interpretation checklist

This note reports the supplied Notebook 02B outputs. It does not claim that the full TIFF export provenance or model generalization has been validated.
