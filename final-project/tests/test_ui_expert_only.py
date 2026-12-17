import numpy as np
import pytest
from PIL import Image

from colorengarde.models import ExpertConditionedUNet
from colorengarde.models.package import save_model_package
from colorengarde.ui.gradio_app import (
    EXPERT_LABELS,
    EXPERT_ONLY_LABEL,
    EXPERT_ONLY_RESULT_NOTE,
    color_grade_all_experts,
)


class _RecordingPredictor:
    """Stand-in for ColorGrader that records exactly what it was handed."""

    def __init__(self, model):
        self.model = model
        self.calls: list[tuple[object, str]] = []

    def predict(self, image, preferences, expert):
        self.calls.append((preferences, expert))
        return np.zeros((4, 4, 3), dtype=np.uint8)


def _image() -> Image.Image:
    return Image.fromarray(np.full((8, 8, 3), 128, dtype=np.uint8))


def test_expert_only_model_returns_five_renditions_and_drops_preferences():
    predictor = _RecordingPredictor(ExpertConditionedUNet(base_channels=4))
    gallery, status = color_grade_all_experts(_image(), {"pref_exposure": 0.5}, predictor=predictor)

    # The expert id is a real input, so every expert gets its own rendition.
    assert len(gallery) == len(EXPERT_LABELS)
    assert [caption for _, caption in gallery] == [f"Expert {label}" for label in EXPERT_LABELS]
    # ... but the preferences never reach a model that would ignore them.
    assert [preferences for preferences, _ in predictor.calls] == [None] * len(EXPERT_LABELS)
    assert [expert for _, expert in predictor.calls] == EXPERT_LABELS
    assert status == EXPERT_ONLY_RESULT_NOTE


def test_expert_only_status_names_the_ignored_control():
    predictor = _RecordingPredictor(ExpertConditionedUNet(base_channels=4))
    _, status = color_grade_all_experts(_image(), {}, predictor=predictor)

    assert "expert-only baseline" in status
    assert "Develop" in status
    assert "no effect" in status


def test_build_ui_expert_only_disables_sliders_but_keeps_five_renditions(tmp_path):
    gradio = pytest.importorskip("gradio")
    from colorengarde.ui.gradio_app import build_ui

    path = tmp_path / "expert_only.pt"
    save_model_package(
        path,
        ExpertConditionedUNet(base_channels=4),
        {
            "architecture_name": "expert_conditioned_unet",
            "base_channels": 4,
            "expert_count": 5,
            "expert_embedding_dim": 32,
            "preference_mean": [0.0] * 7,
            "preference_std": [1.0] * 7,
        },
    )

    interface = build_ui(None, None, None, str(path))
    sliders = [b for b in interface.blocks.values() if isinstance(b, gradio.Slider)]
    buttons = [b for b in interface.blocks.values() if isinstance(b, gradio.Button)]
    html_blocks = [b for b in interface.blocks.values() if isinstance(b, gradio.HTML)]

    # No model selector: every loaded model gets its own row of renditions.
    assert not [b for b in interface.blocks.values() if isinstance(b, gradio.Dropdown)]

    # The only loaded model uses the expert id but not the preferences.
    assert sliders and not any(getattr(s, "interactive", True) for s in sliders)
    assert any("Generate all renditions" == getattr(b, "value", None) for b in buttons)

    results = " ".join(str(getattr(b, "value", "")) for b in html_blocks)
    for letter in EXPERT_LABELS:
        assert f"Expert {letter}" in results
    assert EXPERT_ONLY_LABEL in results
