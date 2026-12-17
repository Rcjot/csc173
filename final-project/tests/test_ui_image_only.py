import numpy as np
import pytest
from PIL import Image

from colorengarde.constants import PREFERENCE_COLUMNS
from colorengarde.models.package import save_model_package
from colorengarde.models.unet import ConditionedUNet, ImageOnlyUNet
from colorengarde.ui.gradio_app import (
    EXPERT_LABELS,
    IMAGE_ONLY_LABEL,
    _results_html,
    color_grade_all_experts,
)


class _FakePredictor:
    """Stand-in for ColorGrader: records the experts it was asked for."""

    def __init__(self, model):
        self.model = model
        self.calls: list[str] = []

    def predict(self, image, preferences, expert):
        self.calls.append(expert)
        return np.zeros((4, 4, 3), dtype=np.uint8)


def _image() -> Image.Image:
    return Image.fromarray(np.full((8, 8, 3), 128, dtype=np.uint8))


def test_image_only_model_returns_a_single_rendition():
    predictor = _FakePredictor(ImageOnlyUNet(base_channels=4))
    gallery, status = color_grade_all_experts(_image(), {"pref_exposure": 0.5}, predictor=predictor)

    assert len(gallery) == 1
    assert gallery[0][1] == IMAGE_ONLY_LABEL
    assert predictor.calls == ["A"]  # one forward pass, not five identical ones
    assert "no effect" in status


def test_conditioned_model_still_returns_all_five_experts():
    predictor = _FakePredictor(ConditionedUNet(base_channels=4))
    gallery, status = color_grade_all_experts(_image(), {"pref_exposure": 0.5}, predictor=predictor)

    assert len(gallery) == len(EXPERT_LABELS)
    assert predictor.calls == EXPERT_LABELS
    assert [caption for _, caption in gallery] == [f"Expert {letter}" for letter in EXPERT_LABELS]
    assert "five expert renditions" in status


def test_missing_image_is_reported_for_both_model_kinds():
    for model in (ImageOnlyUNet(base_channels=4), ConditionedUNet(base_channels=4)):
        gallery, status = color_grade_all_experts(None, {}, predictor=_FakePredictor(model))
        assert gallery == []
        assert "Upload an image" in status


def test_lightbox_payload_marks_single_rendition_and_hides_chips():
    info = {"id": "m0", "label": IMAGE_ONLY_LABEL, "single": True, "badge": "photo only"}
    payload = _results_html(
        [info], [{"gallery": [(_image(), IMAGE_ONLY_LABEL)], "error": None}], _image()
    )

    assert 'data-ceg-single="1"' in payload
    assert 'data-ceg-model="m0"' in payload
    # One rendition: no per-expert slots at all.
    assert 'data-ceg-expert="A"' not in payload
    assert 'data-ceg-expert="*"' in payload
    assert "data-ceg-img" in payload


def test_lightbox_payload_lists_all_experts_for_conditioned_models():
    info = {"id": "m0", "label": "Standard", "single": False, "badge": "photo + sliders + expert"}
    gallery = [(_image(), f"Expert {letter}") for letter in EXPERT_LABELS]
    payload = _results_html([info], [{"gallery": gallery, "error": None}], _image())

    for letter in EXPERT_LABELS:
        assert f'data-ceg-expert="{letter}"' in payload
    assert 'data-ceg-single="0"' in payload


def test_real_image_only_package_round_trips_through_the_ui_helper(tmp_path):
    pytest.importorskip("torch")

    from colorengarde.inference.predictor import ColorGrader

    package_path = tmp_path / "image_only.pt"
    save_model_package(
        package_path,
        ImageOnlyUNet(base_channels=4),
        {
            "architecture_name": "image_only_unet",
            "conditioning": "image_only",
            "base_channels": 4,
            "preference_mean": [0.0] * 7,
            "preference_std": [1.0] * 7,
        },
    )

    predictor = ColorGrader(package_path, device="cpu")
    gallery, _ = color_grade_all_experts(
        _image(), {column: 0.0 for column in PREFERENCE_COLUMNS}, predictor=predictor
    )

    assert len(gallery) == 1
    assert gallery[0][1] == IMAGE_ONLY_LABEL
    assert gallery[0][0].shape == (8, 8, 3)


def test_build_ui_disables_sliders_for_the_image_only_model(tmp_path):
    gradio = pytest.importorskip("gradio")

    from colorengarde.ui.gradio_app import build_ui

    conditioned_path = tmp_path / "conditioned.pt"
    save_model_package(
        conditioned_path,
        ConditionedUNet(base_channels=4),
        {"base_channels": 4, "preference_mean": [0.0] * 7, "preference_std": [1.0] * 7},
    )
    image_only_path = tmp_path / "image_only.pt"
    save_model_package(
        image_only_path,
        ImageOnlyUNet(base_channels=4),
        {
            "architecture_name": "image_only_unet",
            "base_channels": 4,
            "preference_mean": [0.0] * 7,
            "preference_std": [1.0] * 7,
        },
    )

    interface = build_ui(str(conditioned_path), None, str(image_only_path))
    sliders = [b for b in interface.blocks.values() if isinstance(b, gradio.Slider)]
    html_blocks = [b for b in interface.blocks.values() if isinstance(b, gradio.HTML)]

    assert sliders, "no sliders were built"
    # "Standard" consumes the preferences, so the sliders stay live even though an
    # image-only model is loaded next to it.
    assert all(getattr(slider, "interactive", True) for slider in sliders)

    # No model selector any more: both models get their own row of renditions.
    assert not [b for b in interface.blocks.values() if isinstance(b, gradio.Dropdown)]

    results = " ".join(str(getattr(b, "value", "")) for b in html_blocks)
    assert "Standard" in results
    assert IMAGE_ONLY_LABEL in results
    assert "Single rendition" in results           # the image-only model's row
    for letter in EXPERT_LABELS:                   # the conditioned model's row
        assert f"Expert {letter}" in results


def test_is_conditional_matches_the_model_capability():
    from colorengarde.ui.gradio_app import _is_conditional

    assert _is_conditional(_FakePredictor(ImageOnlyUNet(base_channels=4))) is False
    assert _is_conditional(_FakePredictor(ConditionedUNet(base_channels=4))) is True
    assert _is_conditional(None) is True  # unknown predictors keep the conditioned UI
