import numpy as np

from colorengarde.imaging import resize_rgb16


def test_resize_rgb16_returns_original_below_limit():
    image = np.zeros((400, 300, 3), dtype=np.uint16)
    assert resize_rgb16(image, 1024) is image


def test_resize_rgb16_preserves_aspect_ratio():
    image = np.zeros((2000, 1000, 3), dtype=np.uint16)
    resized = resize_rgb16(image, 1024)
    assert resized.shape == (1024, 512, 3)


def test_resize_rgb16_full_resolution():
    image = np.zeros((2000, 1000, 3), dtype=np.uint16)
    assert resize_rgb16(image, 0) is image
