CSC173 Deep Computer Vision Project Proposal
Student: [Your Name], [Student ID]
Date: [Submission Date]

1. Project Title
   Color Engarde: Preference- and Expert-Conditioned Semantic Photo Enhancement
2. Problem Statement
   Photo color grading is often performed manually, and the result depends on both the editor's style and the desired visual outcome. Applying one fixed preset to every photograph can produce inconsistent results because different scenes contain different visual content, such as people, skies, vegetation, and buildings. This project proposes a computer vision system that learns to enhance a photograph according to user-selected editing preferences and a selected editing expert's style. Using the MIT-Adobe FiveK dataset, the project will investigate whether adding semantic scene information can help a deep learning model reproduce expert-edited photographs more effectively.
3. Objectives

- Develop and train a deep computer vision model for preference- and expert-conditioned photo enhancement.
- Use image content, user-selected editing preferences, and expert identity as model inputs.
- Investigate whether semantic information from a pretrained segmentation model improves the quality of generated edits.
- Implement a complete training pipeline covering data preparation, preprocessing, model training, validation, and held-out evaluation.
- Compare a standard conditional U-Net baseline with a semantic-conditioned U-Net extension using consistent data splits and evaluation procedures.
- Build a simple demonstration that accepts a photograph, editing preferences, and an expert-style selection, then produces an enhanced image.

4. Dataset Plan

- Source: MIT-Adobe FiveK Dataset, a public dataset of approximately 5,000 photographs with expert-edited versions.
- Expected data: Each source photograph has edited renditions from five experts, commonly identified as Experts A–E. The project uses the original photograph as input and an expert-edited rendition as the target.
- Classes / labels: This is an image-to-image regression task rather than a conventional image-classification task. The target labels are the expert-edited images and their corresponding expert identities. Seven editing preferences are used as conditioning values:
  - Exposure
  - Contrast
  - Temperature
  - Tint
  - Shadows
  - Vibrance
  - Saturation
- Semantic information: The proposed semantic branch uses a pretrained SegFormer-B0 model fine-tuned on ADE20K. Its semantic categories provide pixel-level scene context; they are auxiliary model inputs, not FiveK ground-truth labels.
- Acquisition: Download the publicly available FiveK data and use the existing project preprocessing pipeline to pair original photographs, expert-edited TIFF images, and catalog editing metadata. The current working subset contains 200 source photographs and their five expert renditions, subject to successful alignment and data-quality checks.
- Data splitting: Split by original source photograph so that different expert renditions of the same source image cannot appear across training, validation, and test sets. Fit preference normalization statistics using the training split only.

## 5. Technical Approach

Architectre overview

The system learns the mapping:

$$\hat{Y} = f_\theta(X, P, E, S)$$

where:

- $X$ is the original input photograph.
- $P$ is the seven-dimensional editing-preference vector.
- $E$ is the selected expert identity (A–E).
- $S$ is semantic information extracted from the photograph.
- $\hat{Y}$ is the predicted enhanced photograph.

The project will implement two model configurations:

1. Baseline — Preference- and Expert-Conditioned U-Net: A U-Net receives the original image. An MLP encodes the editing preferences, while an embedding represents the selected expert. These conditioning features are combined and injected into the U-Net using FiLM-style feature modulation.
2. Proposed extension — Semantic-Conditioned U-Net: A pretrained, frozen SegFormer-B0 produces spatial semantic class-probability maps. A small trainable projection layer converts these maps into feature channels, which are fused with the U-Net encoder features. The preference and expert conditioning mechanisms are retained.
   The comparison will help determine whether adding semantic scene context improves expert- and preference-conditioned photo enhancement. SegFormer supplies semantic class information; the project does not use SAM 2 or claim instance-level object segmentation.
   Model and implementation

- Task: Supervised image-to-image enhancement / regression.
- Baseline model: Conditional U-Net with FiLM-style conditioning.
- Proposed model: Conditional U-Net augmented with frozen SegFormer-B0 semantic features.
- Segmentation model: nvidia/segformer-b0-finetuned-ade-512-512 (pretrained semantic segmentation model).
- Framework: Python and PyTorch, with Hugging Face Transformers for SegFormer.
- Training: Train the U-Net and conditioning/fusion layers using paired original and expert-edited images. Keep SegFormer frozen during the initial semantic experiment.
- Loss and evaluation: Use a masked image-reconstruction loss for training and compare held-out reconstruction metrics and visual results. Report the same evaluation protocol for both model configurations.
- Hardware: Local computer with an NVIDIA RTX 4060 (8 GB VRAM) and 32 GB system RAM. Use conservative image sizes and batch sizes, and reduce batch size if memory limits are reached.
  Training and evaluation pipeline

1. Load the prepared FiveK manifest, source-grouped train/validation/test splits, and training-derived preference-normalization statistics.
2. Load paired original photographs, expert targets, preference values, and expert identities.
3. Apply consistent resizing, cropping, and validity-mask handling.
4. Train the conditional U-Net baseline.
5. Train the semantic-conditioned extension under the same split and comparable training settings.
6. Select checkpoints using validation performance.
7. Evaluate the selected checkpoints on the held-out test split and compare quantitative metrics and visual examples.
8. Package the selected model for a small demonstration interface.
9. Expected Challenges & Mitigations

- Challenge: Limited dataset size. The FiveK dataset contains a finite number of source photographs.
  - Mitigation: Use aligned expert renditions, source-grouped splitting, and suitable crop-based training and augmentation. Avoid allowing renditions of the same source photograph to leak across splits.
- Challenge: Image alignment and differences in image dimensions. Original DNG-derived images and expert TIFF targets may differ slightly in crop, resolution, or alignment.
  - Mitigation: Use the existing preprocessing and alignment pipeline, retain validity masks, and exclude pairs that fail quality checks.
- Challenge: High-resolution image processing and GPU memory limits. SegFormer adds computation and memory requirements.
  - Mitigation: Use SegFormer-B0, freeze its parameters for the initial experiment, process semantic inputs at a controlled resolution, and begin with small batch sizes and smoke tests.
- Challenge: Difference between semantic categories and editing preferences. ADE20K semantic labels do not directly describe how an expert wants an image edited.
  - Mitigation: Treat semantic maps as auxiliary spatial context rather than direct editing instructions. Evaluate whether they improve reconstruction instead of assuming that they do.
- Challenge: Fair comparison between the baseline and semantic extension. Architectural changes can affect initialization and training behavior.
  - Mitigation: Keep data splits, preprocessing, loss, evaluation, and training settings consistent. Where practical, initialize shared U-Net components identically and document any differences.
- Challenge: Subjective nature of photo quality. A numerically close reconstruction may not always look preferable.
  - Mitigation: Combine quantitative held-out metrics with side-by-side visual comparisons of input, expert target, and model prediction.

7. Expected Output
   The expected deliverables are:

- A trained preference- and expert-conditioned U-Net baseline.
- A trained semantic-conditioned U-Net experimental model.
- A comparison of their held-out quantitative results and visual outputs.
- A reproducible preprocessing, training, validation, and evaluation pipeline.
- A simple demonstration interface where a user can upload a photograph, select Expert A–E, adjust the seven editing preferences, and view the predicted enhancement.
  The project's main experimental contribution is the investigation of semantic feature conditioning within a preference- and expert-conditioned photo-enhancement model. Any improvement will be reported based on the actual evaluation results; improvement is not assumed in advance.
