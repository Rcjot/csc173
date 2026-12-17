"""Optional Gradio application for the conditional FiveK model.

Layout: one row per loaded model, each with its expert renditions (A-E) as a compact
strip. Every rendition opens a full-screen before/after viewer. By default it compares
the rendition with the original photograph; either side can be switched to another
model's rendition of the *same* expert (A against A, never A against E).
"""

from __future__ import annotations

import base64
import html
import io
import logging
from pathlib import Path

import numpy as np
from PIL import Image as PILImage

EXPERT_LABELS = ["A", "B", "C", "D", "E"]

# Packages whose model never receives preferences or an expert ID (the image-only
# baseline from Notebook 07.5). Such a model produces one rendition, not five, and
# the sliders/expert selector are meaningless for it.
IMAGE_ONLY_LABEL = "Image-only baseline"
IMAGE_ONLY_SLIDER_NOTE = (
    "**Disabled for the image-only baseline.** This model receives only the photograph: "
    "preferences and expert identity are not inputs, so changing them cannot change the "
    "output."
)
IMAGE_ONLY_RESULT_NOTE = (
    "Generated one rendition with the image-only baseline. It ignores the Develop "
    "preferences and the expert profile, so those controls had no effect."
)

EXPERT_ONLY_LABEL = "Expert-only baseline"
EXPERT_ONLY_SLIDER_NOTE = (
    "**Develop preferences are disabled for the expert-only baseline.** This model "
    "receives the photograph and the expert profile only: the sliders cannot change the "
    "output, but switching expert does."
)
EXPERT_ONLY_RESULT_NOTE = (
    "Generated one rendition per expert with the expert-only baseline. The Develop "
    "preferences are not model inputs, so they had no effect."
)

# Same (X, E) contract as the expert-only baseline, plus the frozen SegFormer prior
# fused into encoder stage 1 (M6). The sliders stay disabled, the five expert
# renditions stay available.
EXPERT_SEMANTIC_LABEL = "Expert-only semantic"
EXPERT_SEMANTIC_SLIDER_NOTE = (
    "**Develop preferences are disabled for the expert-only semantic model.** It "
    "combines the photograph, the expert profile and a frozen ADE20K segmentation "
    "prior; the sliders cannot change the output, but switching expert does."
)
EXPERT_SEMANTIC_RESULT_NOTE = (
    "Generated one rendition per expert with the expert-only semantic model. The "
    "Develop preferences are not model inputs, so they had no effect."
)

# M7 keeps the full (X, P, E) contract but replaces the convolutional encoder with a
# pretrained SegFormer-B0. Sliders and the expert selector stay live; only the label
# differs, so a loaded package is never advertised as the plain U-Net.
SEGFORMER_UNET_LABEL = "SegFormer U-Net"

# Longest side of the images embedded for the comparison viewer. The viewer never
# upsamples beyond the largest rendition (models run on at most 1024 px), so this
# is only a ceiling. With several models on screen the payload holds up to
# 5 x (number of models) full-size JPEGs, so keep it modest.
_LIGHTBOX_MAX_SIDE = 2048
_LIGHTBOX_JPEG_QUALITY = 90
# Thumbnails shown in the result strips (the viewer images are not reused for them).
_THUMB_MAX_SIDE = 640
_THUMB_JPEG_QUALITY = 85

# Absolute Lightroom Develop controls in the fixed training order
# (PREFERENCE_COLUMNS). The minimum/maximum/step values cover the ranges
# observed in the full-catalog survey; defaults sit near the training-split
# means recorded in preference_normalization_v1.json.
PREFERENCE_CONTROLS = (
    {"key": "pref_exposure", "label": "Exposure", "minimum": -4.0, "maximum": 4.0, "step": 0.05, "value": 0.5},
    {"key": "pref_contrast", "label": "Contrast", "minimum": -50.0, "maximum": 100.0, "step": 1.0, "value": 10.0},
    {"key": "pref_temperature", "label": "Temperature", "minimum": 2000.0, "maximum": 10000.0, "step": 10.0, "value": 5500.0},
    {"key": "pref_tint", "label": "Tint", "minimum": -150.0, "maximum": 150.0, "step": 1.0, "value": 0.0},
    {"key": "pref_shadows", "label": "Shadows", "minimum": 0.0, "maximum": 100.0, "step": 1.0, "value": 10.0},
    {"key": "pref_vibrance", "label": "Vibrance", "minimum": -65.0, "maximum": 100.0, "step": 1.0, "value": 10.0},
    {"key": "pref_saturation", "label": "Saturation", "minimum": -52.0, "maximum": 100.0, "step": 1.0, "value": 0.0},
)
PREFERENCE_KEYS = tuple(control["key"] for control in PREFERENCE_CONTROLS)

_CSS = """
#app-header { text-align: center; }
#app-header h1 { font-size: 1.6rem; margin-bottom: 0.1rem; }
#app-header p { color: var(--body-text-color-subdued, #6b7280); margin-top: 0; }
.load-warning { color: var(--error-color, #b91c1c); }
.semantic-note { color: var(--body-text-color-subdued, #6b7280); font-size: 0.9rem; margin-top: -0.4rem; }
.results-hint { color: var(--body-text-color-subdued, #6b7280); font-size: 0.85rem; margin: -0.3rem 0 0 0; }

/* ---- Result strips: one row per model ---- */
.ceg-results { display: flex; flex-direction: column; gap: 0.7rem; }
.ceg-model { border: 1px solid var(--border-color-primary, #e5e7eb); border-radius: 0.75rem;
  padding: 0.5rem 0.6rem 0.6rem; }
.ceg-model-head { display: flex; align-items: baseline; gap: 0.5rem; flex-wrap: wrap; margin-bottom: 0.4rem; }
.ceg-model-name { font-weight: 600; font-size: 0.95rem; }
.ceg-badge { font-size: 0.72rem; padding: 0.05rem 0.5rem; border-radius: 999px;
  border: 1px solid var(--border-color-primary, #d1d5db); color: var(--body-text-color-subdued, #6b7280); }
/* Fixed five-column grid: a single-rendition model gets exactly one normal-sized cell
   instead of one image stretched to the row (which overflowed and scrolled). */
.ceg-strip { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 0.5rem; }
.ceg-cell { position: relative; display: block; width: 100%; aspect-ratio: 4 / 3; overflow: hidden;
  border: 1px solid var(--border-color-primary, #e5e7eb); border-radius: 0.5rem;
  background: var(--background-fill-primary, #111827); cursor: zoom-in; }
.ceg-cell:hover { border-color: var(--color-accent, #6366f1); }
.ceg-cell:focus-visible { outline: 2px solid var(--color-accent, #6366f1); outline-offset: 2px; }
.ceg-cell img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; display: block; }
.ceg-cell-label { position: absolute; right: 0.35rem; bottom: 0.35rem; padding: 0.05rem 0.45rem; border-radius: 999px;
  font-size: 0.72rem; color: #f1f5f9; background: rgba(15, 23, 42, 0.78); pointer-events: none; }
.ceg-cell.empty, .ceg-cell.error { cursor: default; border-style: dashed; background: transparent; }
.ceg-cell.empty .ceg-cell-label, .ceg-cell.error .ceg-cell-label { position: static; display: inline-block;
  margin: 0.4rem; color: var(--body-text-color-subdued, #6b7280); background: transparent; }
.ceg-cell.error .ceg-cell-label { color: var(--error-color, #b91c1c); }
@media (max-width: 700px) { .ceg-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); } }

"""

_SEMANTIC_NOTE = (
    "The ADE20k panel is illustrative: it shows the frozen, pretrained SegFormer "
    "branch's view of the photograph. It is not FiveK ground truth, and it does not "
    "show which regions the enhancement model edits."
)
_SEMANTIC_MISSING_NOTE = (
    "The ADE20k panel is unavailable because no semantic checkpoint was loaded. "
    "Start the app with `--semantic-checkpoint` to show it."
)

_LOGGER = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Image helpers
# --------------------------------------------------------------------------- #
def _to_rgb_pil(image) -> PILImage.Image:
    if isinstance(image, PILImage.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        array = np.asarray(image)
        if array.dtype != np.uint8:
            if np.issubdtype(array.dtype, np.floating) and array.size and array.max() <= 1.0:
                array = array * 255.0
            array = np.clip(array, 0, 255).astype(np.uint8)
        if array.ndim == 2:
            return PILImage.fromarray(array).convert("RGB")
        if array.ndim == 3 and array.shape[2] >= 3:
            return PILImage.fromarray(array[..., :3])
    raise ValueError("The image must be a PIL image or an RGB/RGBA NumPy array")


def _jpeg_data_url(pil: PILImage.Image, quality: int = _LIGHTBOX_JPEG_QUALITY, subsampling: int = 0) -> str:
    buffer = io.BytesIO()
    pil.save(buffer, format="JPEG", quality=quality, subsampling=subsampling)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
def _preferences_from_values(values) -> dict:
    return dict(zip(PREFERENCE_KEYS, values))


def _conditioning_inputs(predictor) -> tuple[str, ...]:
    """Which tensors the predictor's model consumes (mirrors the registry helper)."""
    model = getattr(predictor, "model", None)
    declared = getattr(model, "conditioning_inputs", None)
    if declared is not None:
        return tuple(declared)
    if getattr(model, "accepts_conditions", True) is False:
        return ("image",)
    return ("image", "preferences", "expert_ids")


def _uses_preferences(predictor) -> bool:
    return "preferences" in _conditioning_inputs(predictor)


def _uses_expert(predictor) -> bool:
    return "expert_ids" in _conditioning_inputs(predictor)


def _is_conditional(predictor) -> bool:
    """True when the model consumes the Develop preferences."""
    return _uses_preferences(predictor)


def _is_semantic(predictor) -> bool:
    """True when the package fuses a SegFormer prior (M4, M6)."""
    package = getattr(predictor, "package", {}) or {}
    return "semantic" in str(package.get("architecture_name", ""))


def color_grade_all_experts(image, preferences, predictor=None):
    """Generate one rendition for every supported expert profile.

    Rendition count follows what the model actually consumes:

    - ``(X, P, E)`` / ``(X, E)``: five renditions, one per expert.
    - ``(X)``: one rendition, because the expert id is not an input.

    ``preferences`` is passed only when the model uses it, so a slider move cannot
    silently reach a model that would ignore it.

    Returns ``(gallery, status)`` where ``gallery`` holds ``(rgb, caption)`` pairs.
    """
    if predictor is None:
        raise RuntimeError("A checkpoint-backed predictor is required")
    if image is None:
        return [], "Upload an image first."

    if not _uses_expert(predictor):
        try:
            output = predictor.predict(image, preferences, EXPERT_LABELS[0])
        except Exception as exc:  # noqa: BLE001 - surface failures in the UI
            return [], f"Validation error for the image-only baseline: {exc}"
        return [(output, IMAGE_ONLY_LABEL)], IMAGE_ONLY_RESULT_NOTE

    model_preferences = preferences if _uses_preferences(predictor) else None
    gallery = []
    for expert in EXPERT_LABELS:
        try:
            output = predictor.predict(image, model_preferences, expert)
        except Exception as exc:  # noqa: BLE001 - surface failures in the UI
            return gallery, f"Validation error for Expert {expert}: {exc}"
        gallery.append((output, f"Expert {expert}"))

    if not _uses_preferences(predictor):
        return gallery, (
            EXPERT_SEMANTIC_RESULT_NOTE if _is_semantic(predictor) else EXPERT_ONLY_RESULT_NOTE
        )
    return gallery, "Generated all five expert renditions. Click one to compare with the original."


# --------------------------------------------------------------------------- #
# Result strips + viewer payload
# --------------------------------------------------------------------------- #
def _input_badge(predictor) -> str:
    """Short, honest description of what the model is told."""
    uses_preferences, uses_expert = _uses_preferences(predictor), _uses_expert(predictor)
    if uses_preferences and uses_expert:
        text = "photo + sliders + expert"
    elif uses_expert:
        text = "photo + expert \u00b7 sliders ignored"
    else:
        text = "photo only \u00b7 sliders & expert ignored"
    if _is_semantic(predictor):
        text += " + segmentation prior"
    return text


def _model_infos(model_options: dict) -> list[dict]:
    """Stable per-model metadata used by the strips and the viewer (ids are m0, m1, ...)."""
    return [
        {
            "id": f"m{index}",
            "label": label,
            "single": not _uses_expert(predictor),
            "badge": _input_badge(predictor),
        }
        for index, (label, predictor) in enumerate(model_options.items())
    ]


def _empty_cell(text: str, css: str = "empty", title: str = "") -> str:
    title_attr = f' title="{html.escape(title, quote=True)}"' if title else ""
    return f'<div class="ceg-cell {css}"{title_attr}><span class="ceg-cell-label">{html.escape(text)}</span></div>'


def _image_cell(info: dict, expert: str, caption: str, thumb_url: str) -> str:
    label = html.escape(info["label"], quote=True)
    spoken = f"{label}, {html.escape(caption, quote=True)}"
    return (
        f'<div class="ceg-cell" role="button" tabindex="0" data-ceg-open '
        f'data-ceg-model="{info["id"]}" data-ceg-expert="{expert}" '
        f'aria-label="Compare {spoken}">'
        f'<img src="{thumb_url}" alt="{spoken}" loading="lazy">'
        f'<span class="ceg-cell-label">{html.escape(caption)}</span></div>'
    )


def _row_html(info: dict, cells: list[str]) -> str:
    return (
        '<section class="ceg-model">'
        '<div class="ceg-model-head">'
        f'<span class="ceg-model-name">{html.escape(info["label"])}</span>'
        f'<span class="ceg-badge">{html.escape(info["badge"])}</span>'
        "</div>"
        f'<div class="ceg-strip">{"".join(cells)}</div>'
        "</section>"
    )


def _placeholder_cells(info: dict) -> list[str]:
    if info["single"]:
        return [_empty_cell("Single rendition")]
    return [_empty_cell(f"Expert {expert}") for expert in EXPERT_LABELS]


_EMPTY_PAYLOAD = '<div class="ceg-payload" data-ceg-payload hidden></div>'


def _placeholder_results_html(infos: list[dict]) -> str:
    """Rows with the structure of the results but no images (before generation)."""
    rows = "".join(_row_html(info, _placeholder_cells(info)) for info in infos)
    return f'<div class="ceg-results">{rows}{_EMPTY_PAYLOAD}</div>'


def _results_html(infos: list[dict], entries: list[dict], original) -> str:
    """Strips for every model plus the hidden payload the full-screen viewer reads.

    ``entries[i]`` is ``{"gallery": [(image, caption), ...], "error": str | None}`` and
    lines up with ``infos[i]``. All images are brought to one common size so the viewer
    can overlay any two of them pixel for pixel.
    """
    original_pil = _to_rgb_pil(original)
    outputs = [_to_rgb_pil(output) for entry in entries for output, _ in entry["gallery"]]
    # Never upsample past what the models produced: that would only inflate the payload.
    longest_output = max((max(item.size) for item in outputs), default=max(original_pil.size))
    cap = min(_LIGHTBOX_MAX_SIDE, longest_output, max(original_pil.size))
    shrink = cap / max(original_pil.size)
    target = (max(1, round(original_pil.width * shrink)), max(1, round(original_pil.height * shrink)))

    def prepare(item) -> PILImage.Image:
        pil = _to_rgb_pil(item)
        if pil.size != target:
            pil = pil.resize(target, PILImage.Resampling.LANCZOS)
        return pil

    def thumbnail(pil: PILImage.Image) -> str:
        small = pil.copy()
        small.thumbnail((_THUMB_MAX_SIDE, _THUMB_MAX_SIDE), PILImage.Resampling.LANCZOS)
        return _jpeg_data_url(small, quality=_THUMB_JPEG_QUALITY, subsampling=2)

    payload = [
        '<div data-ceg-img data-ceg-model="original" data-ceg-expert="*" '
        f'data-ceg-src="{_jpeg_data_url(prepare(original_pil))}"></div>'
    ]
    rows = []
    for info, entry in zip(infos, entries):
        payload.append(
            f'<div data-ceg-meta data-ceg-model="{info["id"]}" '
            f'data-ceg-label="{html.escape(info["label"], quote=True)}" '
            f'data-ceg-single="{1 if info["single"] else 0}"></div>'
        )
        slots = ["*"] if info["single"] else list(EXPERT_LABELS)
        captions = ["Single rendition"] if info["single"] else [f"Expert {e}" for e in EXPERT_LABELS]
        cells = []
        for index, (slot, caption) in enumerate(zip(slots, captions)):
            if index < len(entry["gallery"]):
                prepared = prepare(entry["gallery"][index][0])
                payload.append(
                    f'<div data-ceg-img data-ceg-model="{info["id"]}" data-ceg-expert="{slot}" '
                    f'data-ceg-src="{_jpeg_data_url(prepared)}"></div>'
                )
                cells.append(_image_cell(info, slot, caption, thumbnail(prepared)))
            else:
                # The first missing slot is the one that raised; later ones were never attempted.
                verdict = "failed" if index == len(entry["gallery"]) else "skipped"
                cells.append(_empty_cell(f"{caption} {verdict}", css="error", title=entry.get("error") or ""))
        rows.append(_row_html(info, cells))

    return (
        f'<div class="ceg-results">{"".join(rows)}'
        f'<div class="ceg-payload" data-ceg-payload hidden>{"".join(payload)}</div></div>'
    )


def render_all_models(image, preferences, models, infos) -> tuple[str, str]:
    """Run every model on ``image`` and return ``(results_html, status)``.

    ``models`` is an ordered list of ``(label, predictor)``; ``infos`` the matching
    :func:`_model_infos` rows. A model that fails keeps its row (with error cells) and
    never prevents the others from rendering.
    """
    if image is None:
        return _placeholder_results_html(infos), "Upload an image first."

    entries, problems = [], []
    for (label, predictor), info in zip(models, infos):
        gallery, status = color_grade_all_experts(image, preferences, predictor=predictor)
        expected = 1 if info["single"] else len(EXPERT_LABELS)
        error = None if len(gallery) == expected else status
        if error:
            problems.append(f"{label}: {error}")
        entries.append({"gallery": gallery, "error": error})

    rendered = sum(len(entry["gallery"]) for entry in entries)
    if rendered == 0:
        return _placeholder_results_html(infos), " | ".join(problems) or "Nothing was rendered."

    try:
        results = _results_html(infos, entries, image)
    except Exception as exc:  # noqa: BLE001 - report instead of leaving the page blank
        _LOGGER.exception("Could not prepare renditions")
        return _placeholder_results_html(infos), f"Could not prepare the renditions: {exc}"

    status = (
        f"Rendered {rendered} renditions across {len(models)} model"
        f"{'s' if len(models) != 1 else ''}. Click one to compare."
    )
    if problems:
        status += " Problems: " + " | ".join(problems)
    return results, status


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
def build_ui(
    checkpoint_path: str | Path | None,
    semantic_checkpoint_path: str | Path | None = None,
    image_only_checkpoint_path: str | Path | None = None,
    expert_only_checkpoint_path: str | Path | None = None,
    expert_semantic_checkpoint_path: str | Path | None = None,
    segformer_unet_checkpoint_path: str | Path | None = None,
):
    """Build the Gradio interface.

    Any of the six checkpoints may be omitted. Every model that loads gets its own
    row of renditions; there is no model selector. What each model consumes decides
    how its row behaves:

    - ``image_only_checkpoint_path`` — (X): one rendition; sliders and expert ignored.
    - ``expert_only_checkpoint_path`` — (X, E): five renditions; sliders ignored.
    - ``expert_semantic_checkpoint_path`` — (X, E) + SegFormer prior: as above, labelled
      "Expert-only semantic".
    - ``checkpoint_path`` / ``semantic_checkpoint_path`` — (X, P, E): everything live.
    - ``segformer_unet_checkpoint_path`` — (X, P, E) with a SegFormer-B0 encoder (M7):
      everything live, labelled "SegFormer U-Net".
    """
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError("Install the 'ui' extra to use Gradio") from exc

    from ..inference.predictor import ColorGrader
    from ..inference.semantic_preview import (
        render_semantic_preview,
        supports_semantic_preview,
    )

    model_options = {}
    failures = []

    def add_model(label, path):
        if path is None:
            return
        path = Path(path)
        try:
            predictor = ColorGrader(path)
        except Exception as exc:  # noqa: BLE001 - a broken checkpoint must not crash the UI
            failures.append(f"**{label} checkpoint unavailable:** {exc}")
            # Also say it on stderr: a single notice in the page is easy to miss when
            # the reason is a typo'd path, and a missing row then looks like a bug.
            _LOGGER.error("%s checkpoint unavailable (%s): %s", label, path, exc)
            return
        # Never advertise a package under a label its model does not honour.
        inputs = _conditioning_inputs(predictor)
        architecture = str(predictor.package.get("architecture_name", ""))
        if "expert_ids" in inputs and "preferences" not in inputs:
            resolved = EXPERT_SEMANTIC_LABEL if "semantic" in architecture else EXPERT_ONLY_LABEL
        elif "preferences" not in inputs:
            resolved = IMAGE_ONLY_LABEL
        else:
            resolved = label
        # Two packages can resolve to the same label; keep both rather than overwrite.
        unique, suffix = resolved, 2
        while unique in model_options:
            unique, suffix = f"{resolved} ({suffix})", suffix + 1
        model_options[unique] = predictor
        _LOGGER.info("Loaded %s model from %s", unique, path)

    add_model("Standard", checkpoint_path)
    add_model("Semantic", semantic_checkpoint_path)
    add_model(IMAGE_ONLY_LABEL, image_only_checkpoint_path)
    add_model(EXPERT_ONLY_LABEL, expert_only_checkpoint_path)
    add_model(EXPERT_SEMANTIC_LABEL, expert_semantic_checkpoint_path)
    add_model(SEGFORMER_UNET_LABEL, segformer_unet_checkpoint_path)

    if not model_options:
        failures.append(
            "**No usable checkpoint was loaded.** Generation is disabled until a "
            "valid checkpoint is supplied."
        )

    # The illustration only needs the frozen SegFormer branch, so it works with any
    # loaded semantic model.
    semantic_predictor = next(
        (predictor for predictor in model_options.values()
         if supports_semantic_preview(predictor.model)),
        None,
    )
    if semantic_predictor is None:
        failures.append(_SEMANTIC_MISSING_NOTE)
    notice = "\n\n".join(failures)

    infos = _model_infos(model_options)
    models = list(model_options.items())
    uses_sliders = [label for label, predictor in models if _uses_preferences(predictor)]
    ignores_sliders = [label for label, predictor in models if not _uses_preferences(predictor)]
    any_preferences = bool(uses_sliders) or not models
    if not any_preferences:
        slider_note = "**Disabled.** None of the loaded models takes Develop preferences as an input."
    elif ignores_sliders:
        slider_note = (
            f"Used by: {', '.join(uses_sliders)}. "
            f"Ignored by: {', '.join(ignores_sliders)} (their rows will not change when you move a slider)."
        )
    else:
        slider_note = ""

    def generate_callback(image, *values):
        if not models:
            yield _placeholder_results_html(infos), "No model checkpoint is loaded."
            return
        if image is None:
            yield _placeholder_results_html(infos), "Upload an image first."
            return
        # Paint the structure first so the page shows that work is under way.
        yield (
            _placeholder_results_html(infos),
            f"Rendering {len(models)} model{'s' if len(models) != 1 else ''}\u2026",
        )
        yield render_all_models(image, _preferences_from_values(values), models, infos)

    def clear_callback(image):
        # A new/removed photo makes the previous renditions stale.
        return _placeholder_results_html(infos), ""

    def semantic_callback(image):
        if image is None or semantic_predictor is None:
            return None, ""
        try:
            preview = render_semantic_preview(semantic_predictor.model, image)
        except Exception as exc:  # never let the illustration break generation
            _LOGGER.exception("Semantic preview failed")
            return None, f"**Semantic preview failed:** {exc}"
        return preview.rgb, f"**Largest ADE20k segments:** {preview.summary}"

    with gr.Blocks(title="Color En Garde") as interface:
        gr.Markdown(
            "# FiveK Conditional Photo Enhancement\n\n"
            "Upload a photograph and set the Develop preferences. Generation renders every "
            "loaded model side by side, one row per model. Models that do not take the "
            "preferences (or an expert profile) say so in their row.",
            elem_id="app-header",
        )
        if notice:
            gr.Markdown(notice, elem_classes=["load-warning"])

        with gr.Row():
            image = gr.Image(
                type="pil",
                label="Original photograph",
                height=420,
                sources=["upload", "clipboard"],
            )
            semantic_image = gr.Image(
                type="numpy",
                label="ADE20k segments (illustrative)",
                height=420,
                interactive=False,
                buttons=["download", "fullscreen"],
            )

        gr.Markdown(_SEMANTIC_NOTE, elem_classes=["semantic-note"])
        semantic_summary = gr.Markdown("", elem_classes=["semantic-note"])

        sliders = {}
        with gr.Accordion("Develop preferences", open=False):
            gr.Markdown(
                "Absolute Lightroom Develop values, in the same order and units as "
                "the training records."
            )
            if slider_note:
                gr.Markdown(slider_note, elem_classes=["semantic-note"])
            for row_controls in (PREFERENCE_CONTROLS[:4], PREFERENCE_CONTROLS[4:]):
                with gr.Row():
                    for control in row_controls:
                        sliders[control["key"]] = gr.Slider(
                            minimum=control["minimum"],
                            maximum=control["maximum"],
                            step=control["step"],
                            value=control["value"],
                            label=control["label"],
                            scale=1,
                            interactive=any_preferences,
                        )

        with gr.Row():
            run = gr.Button("Generate all renditions", variant="primary", scale=2)
            status = gr.Textbox(
                value="",
                interactive=False,
                show_label=False,
                scale=6,
                lines=1,
            )

        gr.Markdown("## Renditions")
        gr.Markdown(
            "Click any rendition to compare it with the original. In the viewer, either side "
            "can be switched to another model\u2019s rendition of the **same** expert.",
            elem_classes=["results-hint"],
        )
        results = gr.HTML(value=_placeholder_results_html(infos))

        slider_components = [sliders[key] for key in PREFERENCE_KEYS]

        image.change(
            semantic_callback,
            [image],
            [semantic_image, semantic_summary],
        )
        image.change(
            clear_callback,
            [image],
            [results, status],
        )
        run.click(
            generate_callback,
            [image] + slider_components,
            [results, status],
        )
    return interface


_VIEWER_CSS = """
/* ---- Full-screen comparison viewer (appended to <body> by the head script) ---- */
.ceg-lb { position: fixed; inset: 0; z-index: 10000; display: none; flex-direction: column; gap: 0.5rem;
  padding: 0.6rem; background: rgba(8, 10, 18, 0.96); color: #f1f5f9;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
.ceg-lb.open { display: flex; }
.ceg-bar { display: flex; align-items: center; gap: 0.35rem; flex-wrap: wrap; }
.ceg-bar .ceg-group { display: flex; align-items: center; gap: 0.35rem; }
.ceg-bar .ceg-sep { width: 1px; align-self: stretch; background: #334155; margin: 0 0.25rem; }
.ceg-bar button, .ceg-bar select { border: 1px solid #475569; background: #1e293b; color: #f1f5f9; border-radius: 0.4rem;
  padding: 0.3rem 0.6rem; font-size: 0.85rem; line-height: 1.2; cursor: pointer; }
.ceg-bar select { max-width: 13rem; padding-right: 0.3rem; }
.ceg-bar button:hover, .ceg-bar select:hover { background: #334155; }
.ceg-bar button.active { background: #4f46e5; border-color: #818cf8; }
.ceg-bar button:disabled { opacity: 0.35; cursor: default; }
.ceg-bar .ceg-zoom-label { min-width: 3.2rem; text-align: center; font-size: 0.8rem; color: #94a3b8; }
.ceg-bar .ceg-close { margin-left: auto; background: #7f1d1d; border-color: #ef4444; }
.ceg-vp { position: relative; flex: 1; min-height: 0; overflow: hidden; border-radius: 0.5rem; background: #0b1020;
  touch-action: none; user-select: none; cursor: ew-resize; }
.ceg-vp.zoomed { cursor: grab; }
.ceg-vp.panning { cursor: grabbing; }
.ceg-layer { position: absolute; inset: 0; transform-origin: 0 0; --pos: 50%; --inv: 1; }
.ceg-img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; pointer-events: none; }
/* The left-hand image is clipped to the divider; the right-hand image sits underneath. */
.ceg-orig { clip-path: inset(0 calc(100% - var(--pos)) 0 0); }
.ceg-divider { position: absolute; top: 0; bottom: 0; left: var(--pos); width: calc(2px * var(--inv));
  transform: translateX(-50%); background: #fff; box-shadow: 0 0 6px rgba(0, 0, 0, 0.7); pointer-events: none; }
.ceg-handle { position: absolute; top: 50%; left: 50%; width: calc(30px * var(--inv)); height: calc(30px * var(--inv));
  transform: translate(-50%, -50%); border-radius: 50%; background: #fff; color: #111827;
  display: flex; align-items: center; justify-content: center; font-size: calc(14px * var(--inv));
  box-shadow: 0 1px 6px rgba(0, 0, 0, 0.6); pointer-events: auto; cursor: ew-resize; }
.ceg-tag { position: absolute; top: 0.5rem; z-index: 3; padding: 0.15rem 0.55rem; border-radius: 999px;
  background: rgba(15, 23, 42, 0.78); font-size: 0.8rem; pointer-events: none; max-width: 45%;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.ceg-tag-l { left: 0.5rem; }
.ceg-tag-r { right: 0.5rem; }
.ceg-hint { font-size: 0.75rem; color: #94a3b8; text-align: center; }
@media (max-width: 700px) {
  .ceg-lb { padding: 0.3rem; }
  .ceg-bar button, .ceg-bar select { padding: 0.28rem 0.45rem; }
  .ceg-hint { display: none; }
}
"""

_LIGHTBOX_HEAD = "<style>\n" + _VIEWER_CSS + "</style>\n" + r"""
<script>
(function () {
  var EXPERTS = ['A', 'B', 'C', 'D', 'E'];
  var MAX_SCALE = 10;
  var root = null, vp, layer, leftImg, rightImg, tagL, tagR, zoomLabel, selL, selR, group;
  var chips = {};
  var scale = 1, panX = 0, panY = 0;
  var st = { expert: 'A', left: 'original', right: null };
  var cat = null;
  var mode = null, startX = 0, startY = 0, startPanX = 0, startPanY = 0;

  function isOpen() { return root && root.classList.contains('open'); }

  /* ---- catalogue of images, read from the hidden payload at open time ---- */
  function readCatalog() {
    var p = document.querySelector('[data-ceg-payload]');
    if (!p) return null;
    var out = { imgs: {}, meta: {}, order: [] };
    p.querySelectorAll('[data-ceg-meta]').forEach(function (n) {
      out.meta[n.dataset.cegModel] = { label: n.dataset.cegLabel, single: n.dataset.cegSingle === '1' };
      out.order.push(n.dataset.cegModel);
    });
    p.querySelectorAll('[data-ceg-img]').forEach(function (n) {
      var m = n.dataset.cegModel;
      (out.imgs[m] = out.imgs[m] || {})[n.dataset.cegExpert] = n.dataset.cegSrc;
    });
    return out;
  }
  /* A single-rendition model (expert key '*') and the original are valid for every expert;
     expert-conditioned models only offer the expert currently selected. */
  function urlFor(source, expert) {
    var m = cat.imgs[source];
    return m ? (m[expert] || m['*'] || null) : null;
  }
  function labelFor(source, expert) {
    if (source === 'original') return 'Original';
    var meta = cat.meta[source];
    if (!meta) return source;
    return meta.single ? meta.label : meta.label + ' \u00b7 Expert ' + expert;
  }
  function hasExpert(letter) {
    return cat.order.some(function (id) { return cat.imgs[id] && cat.imgs[id][letter]; });
  }
  function available(expert) {
    var list = ['original'];
    cat.order.forEach(function (id) { if (urlFor(id, expert)) list.push(id); });
    return list;
  }

  /* ---- zoom / pan ---- */
  function clampPan() {
    if (scale <= 1.0001) { scale = 1; panX = 0; panY = 0; return; }
    var w = vp.clientWidth, h = vp.clientHeight;
    panX = Math.min(0, Math.max(panX, w - w * scale));
    panY = Math.min(0, Math.max(panY, h - h * scale));
  }
  function apply() {
    clampPan();
    layer.style.transform = 'translate(' + panX + 'px,' + panY + 'px) scale(' + scale + ')';
    layer.style.setProperty('--inv', String(1 / scale));
    zoomLabel.textContent = Math.round(scale * 100) + '%';
    vp.classList.toggle('zoomed', scale > 1.0001);
  }
  function setPos(pct) {
    pct = Math.max(0, Math.min(100, pct));
    layer.style.setProperty('--pos', pct + '%');
  }
  function posFromEvent(e) {
    var r = layer.getBoundingClientRect();
    return ((e.clientX - r.left) / r.width) * 100;
  }
  function zoomAt(factor, cx, cy) {
    var ns = Math.max(1, Math.min(MAX_SCALE, scale * factor));
    if (ns === scale) return;
    panX = cx - (cx - panX) * (ns / scale);
    panY = cy - (cy - panY) * (ns / scale);
    scale = ns;
    apply();
  }
  function zoomCenter(factor) { zoomAt(factor, vp.clientWidth / 2, vp.clientHeight / 2); }
  function resetZoom() { scale = 1; panX = 0; panY = 0; apply(); }

  /* ---- which two images are on screen ---- */
  function setSrc(img, url) {
    if (url && img.getAttribute('src') !== url) img.setAttribute('src', url);
  }
  function fillSelect(sel, avail, value) {
    sel.innerHTML = '';
    avail.forEach(function (id) {
      var o = document.createElement('option');
      o.value = id;
      o.textContent = id === 'original' ? 'Original' : cat.meta[id].label;
      sel.appendChild(o);
    });
    sel.value = value;
  }
  function refresh() {
    var avail = available(st.expert);
    if (avail.indexOf(st.left) < 0) st.left = 'original';
    if (avail.indexOf(st.right) < 0 || st.right === st.left) {
      st.right = avail.filter(function (a) { return a !== st.left; })[0] || st.left;
    }
    fillSelect(selL, avail, st.left);
    fillSelect(selR, avail, st.right);
    setSrc(leftImg, urlFor(st.left, st.expert));
    setSrc(rightImg, urlFor(st.right, st.expert));
    tagL.textContent = labelFor(st.left, st.expert);
    tagR.textContent = labelFor(st.right, st.expert);
    EXPERTS.forEach(function (l) {
      chips[l].classList.toggle('active', l === st.expert);
      chips[l].disabled = !hasExpert(l);
    });
  }
  function step(delta) {
    var i = EXPERTS.indexOf(st.expert);
    for (var n = 0; n < EXPERTS.length; n++) {
      i = (i + delta + EXPERTS.length) % EXPERTS.length;
      if (hasExpert(EXPERTS[i])) { st.expert = EXPERTS[i]; refresh(); return; }
    }
  }

  function build() {
    if (root) return;
    root = document.createElement('div');
    root.className = 'ceg-lb';
    root.setAttribute('aria-hidden', 'true');
    root.setAttribute('role', 'dialog');
    root.innerHTML =
      '<div class="ceg-bar">' +
        '<span class="ceg-group" data-group>' +
          EXPERTS.map(function (l) { return '<button type="button" data-e="' + l + '" title="Expert ' + l + '">' + l + '</button>'; }).join('') +
          '<span class="ceg-sep"></span>' +
        '</span>' +
        '<select data-sel="left" aria-label="Left side"></select>' +
        '<button type="button" data-act="swap" title="Swap sides">\u21c4</button>' +
        '<select data-sel="right" aria-label="Right side"></select>' +
        '<span class="ceg-sep"></span>' +
        '<button type="button" data-act="out" title="Zoom out (-)">\u2212</button>' +
        '<span class="ceg-zoom-label" data-zoom>100%</span>' +
        '<button type="button" data-act="in" title="Zoom in (+)">+</button>' +
        '<button type="button" data-act="fit" title="Fit to screen (0)">Fit</button>' +
        '<button type="button" data-act="close" class="ceg-close" title="Close (Esc)">\u2715 Close</button>' +
      '</div>' +
      '<div class="ceg-vp" data-vp>' +
        '<div class="ceg-layer" data-layer>' +
          '<img class="ceg-img" data-right-img draggable="false" alt="Right-hand image">' +
          '<img class="ceg-img ceg-orig" data-left-img draggable="false" alt="Left-hand image">' +
          '<div class="ceg-divider"><div class="ceg-handle" data-handle>\u21c6</div></div>' +
        '</div>' +
        '<span class="ceg-tag ceg-tag-l" data-tag-l>Original</span>' +
        '<span class="ceg-tag ceg-tag-r" data-tag-r></span>' +
      '</div>' +
      '<div class="ceg-hint">Drag to compare \u00b7 scroll or double-click to zoom \u00b7 drag to pan when zoomed \u00b7 \u2190/\u2192 switch expert \u00b7 Esc to close</div>';
    document.body.appendChild(root);

    vp = root.querySelector('[data-vp]');
    layer = root.querySelector('[data-layer]');
    leftImg = root.querySelector('[data-left-img]');
    rightImg = root.querySelector('[data-right-img]');
    tagL = root.querySelector('[data-tag-l]');
    tagR = root.querySelector('[data-tag-r]');
    zoomLabel = root.querySelector('[data-zoom]');
    selL = root.querySelector('[data-sel="left"]');
    selR = root.querySelector('[data-sel="right"]');
    group = root.querySelector('[data-group]');
    EXPERTS.forEach(function (l) { chips[l] = root.querySelector('[data-e="' + l + '"]'); });

    root.querySelector('.ceg-bar').addEventListener('click', function (e) {
      var btn = e.target.closest('button');
      if (!btn) return;
      if (btn.dataset.e) { st.expert = btn.dataset.e; refresh(); return; }
      var act = btn.dataset.act;
      if (act === 'in') zoomCenter(1.5);
      else if (act === 'out') zoomCenter(1 / 1.5);
      else if (act === 'fit') resetZoom();
      else if (act === 'swap') { var t = st.left; st.left = st.right; st.right = t; refresh(); }
      else if (act === 'close') window.closeCegLightbox();
    });
    /* Choosing the model already on the other side swaps the two instead of showing it twice. */
    selL.addEventListener('change', function () {
      var v = selL.value;
      if (v === st.right) st.right = st.left;
      st.left = v;
      refresh();
    });
    selR.addEventListener('change', function () {
      var v = selR.value;
      if (v === st.left) st.left = st.right;
      st.right = v;
      refresh();
    });

    vp.addEventListener('wheel', function (e) {
      e.preventDefault();
      var r = vp.getBoundingClientRect();
      zoomAt(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX - r.left, e.clientY - r.top);
    }, { passive: false });

    vp.addEventListener('dblclick', function (e) {
      var r = vp.getBoundingClientRect();
      if (scale > 1.0001) resetZoom();
      else zoomAt(3, e.clientX - r.left, e.clientY - r.top);
    });

    vp.addEventListener('pointerdown', function (e) {
      var onHandle = !!e.target.closest('[data-handle]');
      mode = (onHandle || scale <= 1.0001) ? 'divider' : 'pan';
      startX = e.clientX; startY = e.clientY; startPanX = panX; startPanY = panY;
      if (mode === 'divider') setPos(posFromEvent(e));
      else vp.classList.add('panning');
      vp.setPointerCapture(e.pointerId);
    });
    vp.addEventListener('pointermove', function (e) {
      if (!mode) return;
      if (mode === 'divider') setPos(posFromEvent(e));
      else { panX = startPanX + e.clientX - startX; panY = startPanY + e.clientY - startY; apply(); }
    });
    function endPointer() { mode = null; vp.classList.remove('panning'); }
    vp.addEventListener('pointerup', endPointer);
    vp.addEventListener('pointercancel', endPointer);

    document.addEventListener('keydown', function (e) {
      if (!isOpen()) return;
      var inSelect = e.target && e.target.tagName === 'SELECT';
      if (e.key === 'Escape') window.closeCegLightbox();
      else if (inSelect) return;
      else if (e.key === 'ArrowLeft') { e.preventDefault(); step(-1); }
      else if (e.key === 'ArrowRight') { e.preventDefault(); step(1); }
      else if (e.key === '+' || e.key === '=') zoomCenter(1.5);
      else if (e.key === '-') zoomCenter(1 / 1.5);
      else if (e.key === '0') resetZoom();
    });
    window.addEventListener('resize', function () { if (isOpen()) apply(); });
  }

  /* model: the clicked row's id; expert: 'A'-'E', or '*' for a single-rendition model. */
  window.openCegLightbox = function (model, expert) {
    var c = readCatalog();
    if (!c || !c.imgs.original || !c.order.length) return;
    cat = c;
    build();
    group.style.display = cat.order.some(function (id) { return !cat.meta[id].single; }) ? '' : 'none';
    if (EXPERTS.indexOf(expert) >= 0) st.expert = expert;
    else if (!hasExpert(st.expert)) st.expert = EXPERTS.filter(hasExpert)[0] || 'A';
    st.left = 'original';
    st.right = cat.meta[model] ? model : cat.order[0];
    root.classList.add('open');
    root.setAttribute('aria-hidden', 'false');
    document.body.style.overflow = 'hidden';
    scale = 1; panX = 0; panY = 0;
    setPos(50);
    apply();
    refresh();
  };

  window.closeCegLightbox = function () {
    if (!root) return;
    root.classList.remove('open');
    root.setAttribute('aria-hidden', 'true');
    document.body.style.overflow = '';
  };

  /* Delegated, so it keeps working when Gradio re-renders the results. */
  function openFrom(el) { window.openCegLightbox(el.dataset.cegModel, el.dataset.cegExpert); }
  document.addEventListener('click', function (e) {
    var cell = e.target.closest && e.target.closest('[data-ceg-open]');
    if (cell) openFrom(cell);
  });
  document.addEventListener('keydown', function (e) {
    if ((e.key === 'Enter' || e.key === ' ') && e.target && e.target.matches && e.target.matches('[data-ceg-open]')) {
      e.preventDefault();
      openFrom(e.target);
    }
  });
})();
</script>
"""


def main():
    import argparse

    import gradio as gr

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", help="Conditioned model package")
    parser.add_argument("--semantic-checkpoint", help="Semantic-conditioned model package")
    parser.add_argument(
        "--image-only-checkpoint",
        help=(
            "Image-only baseline package (Notebook 07.5). It has no preference or expert "
            "inputs: its row shows one rendition and ignores the sliders."
        ),
    )
    parser.add_argument(
        "--expert-only-checkpoint",
        help=(
            "Expert-only baseline package (Notebook 07.6, X + E). It has no preference "
            "input: its row keeps the five expert renditions but ignores the sliders."
        ),
    )
    parser.add_argument(
        "--expert-semantic-checkpoint",
        help=(
            "Expert-only semantic package (Notebook 08.1, M6: X + E + frozen SegFormer "
            "prior). Same behaviour as --expert-only-checkpoint, labelled 'Expert-only semantic'."
        ),
    )
    parser.add_argument(
        "--segformer-unet-checkpoint",
        help=(
            "SegFormer encoder + conv decoder package (Notebook 10, M7: X + P + E). "
            "Sliders and the expert selector are live; labelled 'SegFormer U-Net'."
        ),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if not (
        args.checkpoint
        or args.semantic_checkpoint
        or args.image_only_checkpoint
        or args.expert_only_checkpoint
        or args.expert_semantic_checkpoint
        or args.segformer_unet_checkpoint
    ):
        parser.error(
            "provide at least one of --checkpoint, --semantic-checkpoint, "
            "--image-only-checkpoint, --expert-only-checkpoint, --expert-semantic-checkpoint, "
            "--segformer-unet-checkpoint"
        )
    # Gradio 6 applies presentation (theme/css/head) at launch time, not on Blocks.
    build_ui(
        args.checkpoint,
        args.semantic_checkpoint,
        args.image_only_checkpoint,
        args.expert_only_checkpoint,
        args.expert_semantic_checkpoint,
        args.segformer_unet_checkpoint,
    ).launch(
        server_name=args.host,
        server_port=args.port,
        theme=gr.themes.Soft(primary_hue="indigo"),
        css=_CSS,
        head=_LIGHTBOX_HEAD,
    )


if __name__ == "__main__":
    main()