# TRACERS

**TRACERS (Transformer-based Rhythm-Aware Chart Encoding and Rendering System)**
is a transformer-based rhythm game chart generation system developed as a
midterm project for CSC 173 – Intelligent Systems. The project explores the
application of transformer architectures in analyzing musical patterns and
automatically generating playable rhythm charts for Sonolus. It aims to reduce
manual chart creation while producing note sequences that align with a song's
rhythm, tempo, and musical structure.

This project is submitted in partial fulfillment of the requirements for
CSC 173 – Intelligent Systems.

## Project Members (Group 6)

- Cejas, Francis Nelson M.
- Haganas, Joshua Ray D.
- Saladaga, Carlo James.

## Demo

Demo video:

[https://www.youtube.com/watch?v=90jZG4HMBcc](https://www.youtube.com/watch?v=90jZG4HMBcc)

The chart preview renderer, drawn here from fake notes — it shows how a chart
grows while the model generates it:

![Chart preview renderer](src/tracers/animations/preview_example.png)

## Highlights

| Area            | Result                                                                                |
| --------------- | ------------------------------------------------------------------------------------- |
| Audio front end | Three-resolution log-Mel spectrograms on a shared 100 Hz timeline, `(3, T, 80)`       |
| Chart grammar   | 4-key charts encoded as one 256-token action alphabet per frame                       |
| Models          | `tracer_np` (local context) and `tracer_global_np` (local + full-song global context) |
| Training        | Teacher forcing, 2,000-frame segments, batch 6, AdamW at 5e-5, 20 epochs, W&B logging |
| Losses          | Binary focal loss on note presence, multi-class focal loss on the action token        |
| Output          | Bestdori/Bandori chart JSON, playable through a compatible Sonolus server             |
| Interface       | Gradio app with live chart preview and downloadable chart JSON                        |

## Pipeline

```text
Audio + BPM/offset
        |
        v
Audio preprocessing
        |
        +-- specs       (3, T, 80) torch.float32
        +-- beat_phase  (T,)       torch.int32
        +-- beat_num    (T,)       torch.int32
        |
        v
AutoOsu-format dataset      (segment crops + one-frame teacher forcing)
        |
        v
PyTorch Transformer         (TracerNpModel / TracerGlobalNpModel)
        |
        +-- np_pred     note presence per frame (sigmoid)
        +-- ns_logits   256-way action token per frame
        |
        v
Bestdori/Bandori chart JSON (predictions_to_json)
        |
        v
Play through a compatible Sonolus server on a phone
```

`T` is the number of 10 ms frames. For example, `T = 9102` represents about
91.02 seconds of audio.

## Repository layout

```text
conf/train.yaml             Hydra training configuration
src/tracers/audio/          Audio loading and tensor preprocessing
src/tracers/datasets/       AutoOsu-format dataset, crops, splits, dataloaders
src/tracers/models/         Transformer models, focal losses, model registry
src/tracers/training/       Trainer (checkpointing, sampling) and metrics
src/tracers/pipelines/      Evaluation / generation / trainer factory helpers
src/tracers/generate/       Prediction-to-chart conversion and debug export
src/tracers/export/         Bestdori chart JSON export
src/tracers/animations/     Chart preview renderer used by the Gradio app
src/tracers/charts/         Bestdori chart parsing utilities
ui/chart_gen.py             Gradio chart generation app
notebooks/                  EDA, training, evaluation and generation notebooks
tests/                      Automated tests
examples/                   Small, commit-safe example charts
data/                       Local datasets and generated files (ignored by Git)
```

## Requirements

- Python 3.11 or newer
- macOS, Linux, or Windows

The project uses PyTorch, Torchaudio, and NumPy. Spectrogram extraction and
resampling follow the original AutoOsu converter's Torchaudio implementation.

## Setup

Clone the repository and enter it:

```bash
git clone https://github.com/fransheeshco/TRACERS.git
cd TRACERS
```

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install TRACERS and its test dependencies:

```bash
python -m pip install -e ".[test]"
```

## Dataset

The model trains on AutoOsu-style preprocessed tensors:

```text
dataset/
  audio/<song_id>.pt                specs, beat_phase, beat_num
  beatmap/4keys/<chart_id>.pt       action tokens
```

Each chart is paired with its audio by the part of its filename before the
first hyphen, e.g. `1003093-108-4.pt` uses `1003093.pt`. Song IDs are split
into train / validation / test with a fixed seed (`split_song_ids`), so charts
from one song never leak across splits. Crops are 2,000 frames, drawn randomly
in training and centered or exhaustive in evaluation.

## Preprocess audio

The preprocessor needs an audio file and timing information. Timing can come
from a Bestdori chart containing exactly one BPM event:

```bash
preprocess-audio \
  "path/to/song.m4a" \
  --chart-json "examples/first-chart.json" \
  --offset-seconds 0
```

If a song has a constant known BPM, provide it directly:

```bash
preprocess-audio \
  "path/to/song.m4a" \
  --bpm 120 \
  --offset-seconds 0
```

`offset-seconds` is the position in the audio at which beat 0 occurs. Like the
original AutoOsu converter, this conversion accepts one constant BPM and does
not estimate BPM or offset automatically.

The output filename is created automatically from the original audio filename.
For example, processing `My Original Song.m4a` produces:

```text
data/processed/My Original Song.pt
```

The preprocessor creates `data/processed/` when necessary. To use a custom
filename or location, provide it as the second positional argument:

```bash
preprocess-audio \
  "path/to/My Original Song.m4a" \
  "data/processed/custom-name.pt" \
  --bpm 120
```

### Output tensors

Load a generated file directly with PyTorch:

```python
import torch

data = torch.load(
    "data/processed/song.pt",
    map_location="cpu",
    weights_only=True,
)

specs = data["specs"]
beat_phase = data["beat_phase"]
beat_num = data["beat_num"]

print(specs.shape, specs.dtype)
print(beat_phase.shape, beat_phase.dtype)
print(beat_num.shape, beat_num.dtype)
```

For one-song model input, add a batch dimension:

```python
specs = specs.unsqueeze(0)            # (1, 3, T, 80)
beat_phase = beat_phase.unsqueeze(0)  # (1, T)
beat_num = beat_num.unsqueeze(0)      # (1, T)
```

The `.pt` dictionary contains exactly `specs`, `beat_phase`, and `beat_num`,
matching the original AutoOsu audio tensor format. A `.npz` output filename
can still be used when NumPy compatibility is required.

### Inspect a tensor file

Use the inspector to view tensor shapes and dtypes:

```bash
inspect-tensors "data/processed/My Original Song.pt"
```

The command also validates that all required tensors are present, their shapes
and dtypes match the TRACERS format, their frame counts agree, and their values
are finite. It reports an actionable error when the file is missing or invalid.

## Preprocessing representation

The audio representation follows the original AutoOsu converter:

| Setting         |                              Value |
| --------------- | ---------------------------------: |
| Sample rate     |                          44,100 Hz |
| Hop length      |                        441 samples |
| Frame rate      |                  100 frames/second |
| FFT sizes       |                   1024, 2048, 4096 |
| Mel bands       |                                 80 |
| Frequency range |                  0 Hz to 11,000 Hz |
| Spectral value  |              Natural-log Mel power |
| Window/padding  | Torchaudio defaults (Hann/reflect) |

The three FFT sizes show the model short transients and longer musical context
on the same 100 Hz timeline. `beat_phase` is the original quantized 1/48-beat
index, and `beat_num` is the original measure-relative beat index in `[0, 4)`.

## Models

All variants share one front end: a 4-layer `Conv2d` stack over the
`(3, T, 80)` spectrogram (strided ×2 in frequency, so `T × 10` tokens of width
320), added to learned beat-phase (49 values), beat-number (4 values) and
difficulty (scalar projection) embeddings. A sinusoidal positional encoding is
applied before the transformer stack.

| Variant               | Registry keys                             | Description                                                                                                                |
| --------------------- | ----------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| `TracerModel`         | —                                         | Base onset (NP) encoder plus action (NS) encoder                                                                           |
| `TracerNpModel`       | `tracer_np`, `local`, `np`                | Adds an explicit note-probability embedding to the action branch, so actions condition on the model's own onset prediction |
| `TracerGlobalModel`   | —                                         | `TracerModel` with a full-song global audio encoder                                                                        |
| `TracerGlobalNpModel` | `tracer_global_np`, `global`, `global_np` | Global context plus the NP probability conditioning                                                                        |

Default hyperparameters from `conf/train.yaml`:

| Hyperparameter                                         | Value               |
| ------------------------------------------------------ | ------------------- |
| `segment_frames` / `max_len`                           | 2,000 frames (20 s) |
| `batch_size`                                           | 6                   |
| `np_hidden_size` / `ns_hidden_size`                    | 256                 |
| `bp_emb_dim` / `bn_emb_dim` / `diff_emb_dim`           | 32 / 16 / 16        |
| `action_emb_dim` / `np_prob_emb_dim`                   | 32 / 16             |
| `global_dim` / `global_tokens`                         | 128 / 512           |
| `global_heads` / `global_num_layers` / `global_ff_dim` | 4 / 2 / 256         |
| `learning_rate` / `weight_decay`                       | 5e-5 / 0.01         |

## Training

Training runs from the model-agnostic notebook template
(`notebooks/model_agnostic_template.py`). Configuration is composed by Hydra
from `conf/train.yaml`; the `MODEL_KEY` and `TASK` variables pick the
architecture and the action to run (`evaluate`, `generate_val`,
`generate_custom`).

```python
MODEL_KEY = "tracer_np"     # or "tracer_global_np"
TASK = "evaluate"
```

`setup_project()` resolves the project root, adds `src/` to `sys.path`, composes
the Hydra config and selects CUDA when available. Training logs to Weights &
Biases (`log_to_wandb`, `wandb_project: tracer`) and writes checkpoints under
`checkpoints/`.

### Losses

- **NP (onset) branch** — binary focal loss with `gamma=2.0` and `pos_weight`
  0.8 that down-weights easy negatives, scaled by `np_loss_multiplier=3.0`.
- **NS (action) branch** — multi-class focal loss over the 256 action tokens
  with `gamma=3.0` and 0.5 weight on the majority no-op class.

### Label alignment

Samples reproduce AutoOsu's one-frame teacher-forcing alignment:

```text
features / onsets : frames [start + 1, ..., start + L]
decoder input     : actions [start,     ..., start + L - 1]
target actions    : actions [start + 1, ..., start + L]
```

A `loss_mask` drops the frame where a crop cuts through a long note, so the
model never trains on a broken start/end pair.

## Evaluation

`compute_metrics` reports precision, recall and F1 for three views, computed
only on valid (unpadded, unmasked) frames:

1. **Onset detection** — `np_pred >= 0.5` against ground-truth onsets.
2. **Action event detection** — a non-empty predicted token against a non-empty
   ground-truth token, i.e. is _something_ happening on this frame.
3. **Action identity** — exact 256-way token accuracy on frames where both the
   prediction and the target are non-empty.

Run evaluation from the template notebook:

```python
from tracers.pipelines.evaluate import run_evaluation

run_evaluation(trainer, val_loader, checkpoint="checkpoints/01488/best.pt")
```

`notebooks/eval_autoosu_baseline.py` runs the same dataloader and metric code
against the original AutoOsu reference model, so the baseline and TRACERS are
scored on identical inputs.

## Generation and export

Generation walks the song in `segment_frames` windows and feeds each window's
previous output back in as context:

```python
from tracers.pipelines.generate import run_custom_generation
from tracers.export.chart import export_generated_chart

generated, debug = run_custom_generation(
    trainer,
    audio_pt,
    difficulty=5,
    segment_frames=2000,
    temperature=0.6,     # None = greedy
)

events = export_generated_chart(generated, "chart.json", bpm=120, offset_ms=0)
```

`select_action()` in `tracers/training/trainer.py` supports greedy decoding or
temperature / top-k / top-p sampling. Action tokens are decoded to per-lane
hits with base-4 encoding, frame indices are converted to milliseconds and then
to musical beats, and the result is written as a Bestdori event list (a `BPM`
header plus `Note` events) that a Sonolus server can load.

### Live preview and Gradio UI

`ui/chart_gen.py` wraps the pipeline in a Gradio app: upload audio, set
BPM / offset / difficulty / seed / temperature, watch the chart being drawn
while the model generates, then download the chart JSON.

```bash
python ui/chart_gen.py
```

The renderer (`src/tracers/animations/chart_preview.py`) draws only the frames
generated so far, with a green generation front, three columns of ~7 seconds
each (20 s visible), pink diamonds for taps, green ovals plus a stretched body
for holds, and orphaned hold ends highlighted so grammar problems are visible.
See `src/tracers/animations/README.md` for asset layout and integration details.

## Run tests

With the virtual environment active:

```bash
pytest
```

The tests cover AutoOsu beat quantization, rejection of tempo changes, Bestdori
BPM parsing, tensor shapes and dtypes, PyTorch saving/loading, missing-file
errors, and the UI helpers (tensor validation, non-overwriting chart paths).

## Data and Git

Do not commit songs, generated tensors, or model checkpoints. Place them under:

```text
data/raw/
data/processed/
data/checkpoints/
```

These paths and common audio/model file extensions are excluded by
`.gitignore`. This keeps copyrighted media and large generated artifacts out of
the repository.

## Project status

Implemented:

- Audio decoding with libsndfile and FFmpeg fallback
- Mono conversion and 44.1 kHz resampling
- Three-resolution log-Mel extraction
- Frame-aligned beat features
- Bestdori BPM parsing
- Native PyTorch `.pt` output
- AutoOsu-format dataset with segment crops, teacher forcing and loss masking
- Span-aware action tokenization (256 tokens, base-4 lanes)
- `tracer_np` and `tracer_global_np` transformer models
- Focal losses, trainer with W&B logging and checkpointing
- Onset / action / action-identity metrics and AutoOsu baseline evaluation
- Segment-wise generation with temperature / top-k / top-p sampling
- Prediction to Bestdori JSON export
- Gradio app with a live chart preview renderer

Next steps:

- Train longer and report a final metric table on the held-out split
- Calibrate the onset threshold and sampling settings for playability
- Export to other rhythm game chart formats
