"""Illustrative ADE20k segmentation preview for semantic checkpoints.

The frozen pretrained SegFormer branch inside :class:`SemanticConditionedUNet`
never receives segmentation supervision from FiveK. Its argmax map is shown to
explain what the branch sees; it is not a FiveK ground truth and does not prove
that the U-Net edits objects semantically.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

DEFAULT_MIN_FRACTION = 0.004
DEFAULT_MAX_LABELS = 6
DEFAULT_MIN_SEPARATION = 0.12
DISPLAY_MAX_DIMENSION = 768
PALETTE_SIZE = 20
_OVERLAY_ALPHA = 0.45

_SEMANTIC_ATTRIBUTES = ("semantic_model", "semantic_mean", "semantic_std", "semantic_input_size")


@dataclass(frozen=True)
class SemanticSegment:
    label: str
    fraction: float
    centroid: tuple[float, float]


@dataclass(frozen=True)
class SemanticPreview:
    rgb: np.ndarray
    segments: tuple[SemanticSegment, ...]

    @property
    def summary(self) -> str:
        if not self.segments:
            return "No ADE20k segments cover at least 0.4% of the frame."
        return " · ".join(f"{segment.label} {format_share(segment.fraction)}" for segment in self.segments)


def format_share(fraction: float) -> str:
    pct = fraction * 100.0
    return f"{pct:.0f}%" if pct >= 1.0 else f"{pct:.1f}%"


def supports_semantic_preview(model: Any) -> bool:
    return all(hasattr(model, attribute) for attribute in _SEMANTIC_ATTRIBUTES)


def predict_ade20k(model: Any, image: Image.Image) -> np.ndarray:
    """Return an ADE20k argmax map with the input image's aspect ratio.

    The image is letterboxed into the segmenter's square input. Padding is
    cropped out of the returned map, so every cell corresponds to image content.
    """
    if not supports_semantic_preview(model):
        raise ValueError("Model has no frozen semantic branch")

    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    height, width = rgb.shape[:2]
    size = int(model.semantic_input_size)
    scale = size / max(height, width)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    resized = np.asarray(
        Image.fromarray(rgb).resize((resized_width, resized_height), Image.Resampling.LANCZOS)
    )

    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    top = (size - resized_height) // 2
    left = (size - resized_width) // 2
    canvas[top : top + resized_height, left : left + resized_width] = resized

    device = model.semantic_mean.device
    tensor = torch.from_numpy(canvas.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    tensor = tensor.to(device)
    tensor = (tensor - model.semantic_mean) / model.semantic_std

    with torch.inference_mode():
        logits = model.semantic_model(pixel_values=tensor).logits
    label_map = logits.argmax(dim=1)[0].detach().cpu().numpy().astype(np.int32)
    return label_map[top : top + resized_height, left : left + resized_width]


def segment_labels(
    label_map: np.ndarray,
    id2label: dict[int, str],
    *,
    min_fraction: float = DEFAULT_MIN_FRACTION,
    max_labels: int = DEFAULT_MAX_LABELS,
    min_separation: float = DEFAULT_MIN_SEPARATION,
) -> tuple[SemanticSegment, ...]:
    """Largest 8-connected segments of an argmax map, with class names and area share."""
    total = label_map.size
    min_pixels = max(1, round(min_fraction * total))
    candidates: list[SemanticSegment] = []

    for class_id in np.unique(label_map):
        mask = np.ascontiguousarray(label_map == class_id, dtype=np.uint8)
        count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        name = str(id2label.get(int(class_id), class_id)).replace("_", " ").strip()
        for component_id in range(1, count):
            area = stats[component_id, cv2.CC_STAT_AREA]
            if area < min_pixels:
                continue
            center_x, center_y = centroids[component_id]
            candidates.append(SemanticSegment(name, area / total, (float(center_x), float(center_y))))

    candidates.sort(key=lambda segment: segment.fraction, reverse=True)
    threshold = (min_separation * label_map.shape[1]) ** 2
    selected: list[SemanticSegment] = []
    for segment in candidates:
        if len(selected) >= max_labels:
            break
        center_x, center_y = segment.centroid
        if any(
            (center_x - other.centroid[0]) ** 2 + (center_y - other.centroid[1]) ** 2 < threshold
            for other in selected
        ):
            continue
        selected.append(segment)
    return tuple(selected)


def _palette() -> np.ndarray:
    colors = np.zeros((PALETTE_SIZE, 3), dtype=np.uint8)
    for index in range(PALETTE_SIZE):
        rgb = cv2.cvtColor(
            np.array([[[round(index * 180 / PALETTE_SIZE), 200, 255]]], dtype=np.uint8),
            cv2.COLOR_HSV2RGB,
        )[0, 0]
        colors[index] = rgb
    return colors


def _label_font(size_px: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size_px)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _place_label(
    draw: ImageDraw.ImageDraw,
    text: str,
    center: tuple[float, float],
    font: ImageFont.ImageFont,
    bounds: tuple[int, int],
    occupied: list[tuple[int, int, int, int]],
) -> None:
    width, height = bounds
    bbox = draw.textbbox(center, text, font=font, anchor="mm", stroke_width=2)
    box_width = bbox[2] - bbox[0]
    box_height = bbox[3] - bbox[1]
    padding = 2

    offsets = [(0, 0)]
    step_y = box_height + 6
    step_x = box_width / 2 + 8
    for level in (1, 2):
        offsets.extend([(0, -step_y * level), (0, step_y * level),
                        (-step_x, 0), (step_x, 0)])

    for offset_x, offset_y in offsets:
        x = center[0] + offset_x
        y = center[1] + offset_y
        candidate = draw.textbbox((x, y), text, font=font, anchor="mm", stroke_width=2)
        shift_x = max(0, padding - candidate[0]) - max(0, candidate[2] - (width - padding))
        shift_y = max(0, padding - candidate[1]) - max(0, candidate[3] - (height - padding))
        candidate = (
            candidate[0] + shift_x,
            candidate[1] + shift_y,
            candidate[2] + shift_x,
            candidate[3] + shift_y,
        )
        if any(
            candidate[0] < other[2] and candidate[2] > other[0]
            and candidate[1] < other[3] and candidate[3] > other[1]
            for other in occupied
        ):
            continue
        draw.text(
            (x + shift_x, y + shift_y),
            text,
            font=font,
            fill="white",
            anchor="mm",
            stroke_width=2,
            stroke_fill="black",
        )
        occupied.append(candidate)
        return


def render_semantic_preview(
    model: Any,
    image: Image.Image,
    *,
    max_dimension: int = DISPLAY_MAX_DIMENSION,
) -> SemanticPreview:
    """Render the labeled ADE20k argmax overlay and its segment summary."""
    display = image.convert("RGB")
    longest = max(display.size)
    if max_dimension > 0 and longest > max_dimension:
        scale = max_dimension / longest
        display = display.resize(
            (max(1, round(display.width * scale)), max(1, round(display.height * scale))),
            Image.Resampling.LANCZOS,
        )

    label_map = predict_ade20k(model, display)
    id2label = model.semantic_model.config.id2label
    segments = segment_labels(label_map, id2label)

    map_display = cv2.resize(
        label_map.astype(np.int32),
        (display.width, display.height),
        interpolation=cv2.INTER_NEAREST,
    )
    color_layer = _palette()[map_display % PALETTE_SIZE]
    base = np.asarray(display, dtype=np.float32)
    overlay = (base * (1.0 - _OVERLAY_ALPHA) + color_layer.astype(np.float32) * _OVERLAY_ALPHA)
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    annotated = Image.fromarray(overlay)

    draw = ImageDraw.Draw(annotated)
    font = _label_font(max(12, round(display.width / 42)))
    map_height, map_width = label_map.shape
    scale_x = display.width / map_width
    scale_y = display.height / map_height
    occupied: list[tuple[int, int, int, int]] = []
    for segment in segments:
        draw_center = (segment.centroid[0] * scale_x, segment.centroid[1] * scale_y)
        _place_label(
            draw,
            f"{segment.label} {format_share(segment.fraction)}",
            draw_center,
            font,
            annotated.size,
            occupied,
        )

    return SemanticPreview(rgb=np.asarray(annotated), segments=segments)
