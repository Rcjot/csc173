# CSC173 Deep Computer Vision Project Progress Report

**Student:** Joshua Ray D. Haganas, 2023-0058  
**Date:** 2026-12-05  
**Repository:** [https://github.com/Rcjot/color-engarde](https://github.com/Rcjot/color-engarde)

## 📊 Current Status

| Milestone                        | Status       | Notes                                                                                                                      |
| -------------------------------- | ------------ | -------------------------------------------------------------------------------------------------------------------------- |
| Dataset Preparation              | ✅ Completed | 1,000 expert-edited renditions over 200 source photographs prepared; 966 eligible pairs (198 sources) split 614/158/194    |
| Initial Training                 | ✅ Completed | Preference + expert conditioned U-Net trained for 50 of 60 epochs; best validation checkpoint at epoch 38                  |
| Baseline Evaluation              | ✅ Completed | Held-out test masked L1 0.091750, masked PSNR 19.37 dB on 194 pairs                                                        |
| Semantic Architecture Experiment | ✅ Completed | Same protocol with a frozen SegFormer-B0 ADE20k prior fused into the first encoder stage; test masked L1 0.100871          |
| Architecture Comparison          | ✅ Completed | The semantic variant was worse on validation and test, and 61% slower per epoch, so the plain conditioned U-Net is adopted |
| Conditioning Ablations           | ⏳ Next      | Image-only, expert-only and semantic baselines, plus condition-sensitivity checks and a second seed                        |

## 1. Dataset Progress

- **Total images:** 1,000 expert-edited renditions (five per source photograph) over 200 source photographs, drawn from the MIT-Adobe FiveK catalog.
- **Train/Val/Test split:** 614/158/194 expert–source pairs, i.e. 126/32/40 source photographs. The split is source-grouped: all five expert renditions of one photograph stay in the same partition, so no source is seen in two splits.
- **Conditioning signals (instead of classes):** seven numerical Lightroom Develop controls in a fixed order — Exposure, Contrast, Temperature, Tint, Shadows, Vibrance, Saturation — plus a categorical expert identity A–E. 966 of the 1,000 renditions have all seven values present and numeric; records with missing values stay in the metadata manifest but are excluded from training.
- **Preprocessing applied:** DNG rendered once per source through a fixed rawpy contract (AHD demosaic, camera white balance, no auto-brightness, 16-bit sRGB output); expert TIFF targets converted through their embedded ICC profile into the same working space; geometry verified with SIFT + RANSAC (45/45 strong matches on the pilot, median reprojection error 0.33 px); center crops to the common geometry with validity masks (mean 98.9% valid pixels, minimum 83.1%); synchronized 256×256 crops — random for training, deterministic center crop for validation and test.

**Sample data preview:** one source photograph and the five expert edits the model is trained to reproduce (input render first):

![Dataset Sample](images/dataset_sample.png)

## 2. Training Progress

Both models use the same data, crops, schedule and seed: batch size 4, 256×256 patches, `base_channels` 16, AdamW at `lr=2e-4` / `wd=1e-5`, AMP, gradient clipping at 1.0, a 60-epoch budget with ReduceLROnPlateau and early stopping (patience 12) on validation masked L1, seed 42. Checkpoint selection uses validation data only; the test split is read once, after training.

**Training Curves (so far)**

![Loss Curve](images/loss_curve.png)

![PSNR Curve](images/psnr_curve.png)

**Current Metrics — adopted model (Notebook 08), selected checkpoint (epoch 38):**

| Metric      | Train    | Val      | Held-out Test |
| ----------- | -------- | -------- | ------------- |
| Masked L1   | 0.0910   | 0.0855   | 0.0918        |
| Masked PSNR | 19.15 dB | 19.83 dB | 19.37 dB      |

**Model comparison (194 test pairs, 40 source photographs):**

| Metric                         | Notebook 08 — Conditioned U-Net | Notebook 09 — + SegFormer prior |    Δ (09 − 08) |
| ------------------------------ | ------------------------------: | ------------------------------: | -------------: |
| Trainable parameters           |                       2,041,139 |                       2,044,131 |         +2,992 |
| Frozen segmentation parameters |                               — |                       3,752,694 |              — |
| Best epoch                     |                              38 |                              38 |              0 |
| Best validation masked L1      |                        0.085491 |                        0.090805 |      +0.005314 |
| Test masked L1                 |                        0.091750 |                        0.100871 |  **+0.009121** |
| Test masked PSNR               |                      19.3738 dB |                       18.434 dB |  **−0.940 dB** |
| Mean epoch time                |                          43.2 s |                          69.7 s | +26.5 s (+61%) |

Per-expert held-out masked L1 shows the same ordering for both models (B easiest, D hardest):

| Expert      | A      | B      | C      | D      | E      |
| ----------- | ------ | ------ | ------ | ------ | ------ |
| Notebook 08 | 0.0882 | 0.0830 | 0.0884 | 0.1095 | 0.0901 |
| Notebook 09 | 0.1050 | 0.0888 | 0.1008 | 0.1153 | 0.0957 |

Tracking: Weights & Biases runs for Notebook 08 (`3by37er7`) and Notebook 09 (`mcb6wat1`) on the self-hosted instance; losses, PSNR, learning rate, timings and sample panels are recorded per epoch, and the run URL is stored in each experiment's metadata.

**Reading:** the conditioned U-Net reconstructs expert renditions at roughly 0.09 masked L1 and 19.4 dB PSNR on photographs it never saw. Adding a frozen ADE20k segmentation prior does not help: it is 0.009 worse in test L1, no better on validation, and 61% slower per epoch. These are pixel metrics on a 200-source subset with one seed, so the absolute numbers describe this subset, not FiveK as a whole.

## 3. Challenges Encountered & Solutions

| Issue                                                                                     | Status          | Resolution                                                                                                                                                                               |
| ----------------------------------------------------------------------------------------- | --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Five different expert targets share one input image, so the target is ambiguous per input | ⏳ Ongoing      | Made the expert identity an explicit model input (learned embedding) instead of letting the network average the renditions; per-expert error is now reported separately                  |
| DNG render and expert TIFF differ in color encoding and crop geometry                     | ✅ Fixed        | Fixed the rawpy render contract, converted TIFFs through their embedded ICC profile, verified alignment with SIFT + RANSAC, and carry a validity mask so crop edges never enter the loss |
| Missing / non-numeric Develop values in some catalog records                              | ✅ Fixed        | Records with all seven values are trained on (966 of 1,000); the rest stay in the manifest and are filtered at Dataset construction, never zero-filled                                   |
| 8 GB VRAM ceiling                                                                         | ✅ Fixed        | 256×256 patches, batch 4, 16 base channels, AMP and gradient clipping; 194-pair test scoring runs in chunks                                                                              |
| Source-image leakage between splits                                                       | ✅ Fixed        | Source-grouped split; every rendition of a photograph lands in one partition                                                                                                             |
| SegFormer prior adds cost without improving reconstruction                                | ⏳ Ongoing      | Measured and documented; the plain conditioned U-Net remains the model of record, the semantic variant is kept as a negative result                                                      |
| Single seed per model                                                                     | ⏳ Planned      | A second seed and a paired bootstrap over source photographs before treating small differences as real                                                                                   |
| Full-dataset storage and preprocessing                                                    | ⏭️ Out of scope | The 5,000-source download and preprocessing are not part of this submission; every number here is from the 200-source available subset                                                   |
| Full-resolution inference                                                                 | ⏭️ Out of scope | The inference path resizes to a fixed maximum dimension; tiled seam-safe inference is left as future work                                                                                |

## 4. Next Steps (Ablation Models)

The remaining work is model-side, not data-side. Each ablation uses the same 614/158/194 records, crops, schedule and seed as the adopted Notebook 08 model.

- [ ] Image-only baseline `g(X)` — no preferences, no expert ID — to measure what conditioning actually buys
- [ ] Expert-only baseline `f(X, E)` — separates "knowing which expert" from "knowing the Develop values"
- [ ] Semantic baseline `f(X, P, E)` + frozen SegFormer prior, kept as the documented negative result
- [ ] Second seed for each model, reporting the spread instead of a single number
- [ ] Preference-sensitivity test: hold the photograph fixed and move one Develop control at a time
- [ ] Expert-sensitivity test: hold the photograph and preferences fixed and switch expert profile
- [ ] Record the 5-minute demo video (input, sliders, expert selection, output)
- [ ] Write the final README with datasets, metrics, artifacts, limitations and run instructions
