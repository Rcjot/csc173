"""Render the README's inference gallery from a trained model package.

For each photograph in ``docs/demo_samples/`` this script runs the packaged
``(X, P, E)`` model under a few named editing presets and writes one composite
strip per photograph to ``docs/images/inference/``. Each strip shows, in order:

    input | expert A | expert B | expert C | expert D | expert E

for the same preference vector, so a row isolates what the *expert profile*
changes. The presets below are fixed, in the exact Lightroom Develop units the
model was trained on, and every sample is rendered — nothing is cherry-picked.

The numbers under each tile are the mean absolute change from the input, in
8-bit levels. There is no target for these photographs, so they are a cue for
how far a profile moved the image, not a quality score.

For this demo the samples are already rendered RGB JPEGs, so the DNG rendering
stage is bypassed; a product build would start from the DNG.

Usage
-----
    python scripts/make_inference_examples.py \
        --checkpoint outputs/checkpoints/best_segformer_unet_detail_512_package.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from PIL.ImageFont import FreeTypeFont

from colorengarde.inference.predictor import ColorGrader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLES = PROJECT_ROOT / "docs" / "demo_samples"
OUTPUT = PROJECT_ROOT / "docs" / "images" / "inference"

# Exposure in EV; Contrast/Tint/Shadows/Vibrance/Saturation on Lightroom's
# -100..100 scale; Temperature in kelvin. Moderate user-style requests, not
# extremes — see the sensitivity table in the README before reading these as
# strong slider control.
PRESETS: dict[str, dict[str, float]] = {
    "neutral": {
        "Exposure": 0.0,
        "Contrast": 0.0,
        "Temperature": 5500.0,
        "Tint": 0.0,
        "Shadows": 0.0,
        "Vibrance": 0.0,
        "Saturation": 0.0,
    },
    "warm_punch": {
        "Exposure": 0.25,
        "Contrast": 22.0,
        "Temperature": 7200.0,
        "Tint": 8.0,
        "Shadows": 18.0,
        "Vibrance": 28.0,
        "Saturation": 9.0,
    },
    "moody_cool": {
        "Exposure": -0.35,
        "Contrast": 30.0,
        "Temperature": 4100.0,
        "Tint": -6.0,
        "Shadows": -12.0,
        "Vibrance": -8.0,
        "Saturation": -16.0,
    },
}

EXPERTS = ("A", "B", "C", "D", "E")
TILE_WIDTH = 300

# The presets above use Lightroom's display names; the model's vector wants the
# manifest names, in PREFERENCE_COLUMNS order.
_DEVELOP_NAMES = (
    "Exposure",
    "Contrast",
    "Temperature",
    "Tint",
    "Shadows",
    "Vibrance",
    "Saturation",
)
_PREF_KEYS = tuple(f"pref_{name.lower()}" for name in _DEVELOP_NAMES)


def _preference_dict(preset: str) -> dict[str, float]:
    values = PRESETS[preset]
    return {key: float(values[name]) for key, name in zip(_PREF_KEYS, _DEVELOP_NAMES)}


def _font(size: int) -> FreeTypeFont | None:
    try:
        return FreeTypeFont("DejaVuSans.ttf", size)
    except OSError:
        return None


def _tile(image: Image.Image | np.ndarray, label: str, sub: str = "") -> Image.Image:
    im = image if isinstance(image, Image.Image) else Image.fromarray(image)
    height = max(1, round(TILE_WIDTH * im.height / im.width))
    im = im.resize((TILE_WIDTH, height), Image.Resampling.LANCZOS)

    bar = 32 if sub else 22
    canvas = Image.new("RGB", (TILE_WIDTH, height + bar), (24, 24, 27))
    canvas.paste(im, (0, 0))

    draw = ImageDraw.Draw(canvas)
    font = _font(12)
    draw.text((6, height + 3), label, fill=(240, 240, 240), font=font)
    if sub:
        draw.text((6, height + 17), sub, fill=(150, 150, 160), font=font)
    return canvas


def _delta_note(graded: np.ndarray, original: np.ndarray) -> str:
    """Mean absolute change from the input, in 8-bit levels (no target exists)."""
    diff = np.abs(graded.astype(np.float32) - original.astype(np.float32))
    return f"mean|Δ| {diff.mean():.1f}/255"


def render_strip(
    grader: ColorGrader,
    image: Image.Image,
    stem: str,
    preset_name: str,
    preferences: dict[str, float],
) -> Image.Image:
    original = np.asarray(image.convert("RGB"))
    tiles = [_tile(original, "input", "fixed")]

    for expert in EXPERTS:
        graded = grader.predict(image, preferences, expert)
        # The predictor works at the package's max dimension and returns that
        # resolution, so compare against a matching downsample of the input.
        reference = np.asarray(
            Image.fromarray(original).resize(
                (graded.shape[1], graded.shape[0]), Image.Resampling.LANCZOS
            )
        )
        tiles.append(_tile(graded, f"expert {expert}", _delta_note(graded, reference)))

    width = sum(t.width for t in tiles) + 3 * (len(tiles) - 1)
    height = max(t.height for t in tiles)
    strip = Image.new("RGB", (width, height + 20), (14, 14, 16))
    x = 0
    for tile in tiles:
        strip.paste(tile, (x, 18))
        x += tile.width + 3

    ImageDraw.Draw(strip).text(
        (8, 3), f"{stem}  ·  preset: {preset_name}", fill=(230, 230, 235), font=_font(13)
    )
    return strip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="outputs/checkpoints/best_segformer_unet_detail_512_package.pt",
        help="model package that consumes (X, P, E)",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--presets", nargs="*", default=list(PRESETS))
    parser.add_argument("--samples", nargs="*", default=None, help="sample stems to render")
    parser.add_argument("--quality", type=int, default=85)
    args = parser.parse_args()

    grader = ColorGrader(args.checkpoint, args.device)
    if not (grader.uses_preferences and grader.uses_expert):
        raise SystemExit(
            f"{args.checkpoint} consumes {grader.conditioning_inputs}; the gallery needs (X, P, E)"
        )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    files = sorted(SAMPLES.glob("*.jpg"))
    if args.samples:
        wanted = set(args.samples)
        files = [f for f in files if f.stem in wanted]
    if not files:
        raise SystemExit("no samples matched")

    for path in files:
        with Image.open(path) as handle:
            handle.load()
            image = handle.convert("RGB")
        for preset in args.presets:
            if preset not in PRESETS:
                raise SystemExit(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
            strip = render_strip(
                grader, image, path.stem, preset, _preference_dict(preset)
            )
            out = OUTPUT / f"{path.stem}__{preset}.jpg"
            strip.save(out, quality=args.quality, optimize=True)
            print(f"{out.relative_to(PROJECT_ROOT)}  {strip.width}x{strip.height}")


if __name__ == "__main__":
    main()
