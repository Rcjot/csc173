"""SIFT/RANSAC alignment helpers for paired DNG/TIFF preprocessing."""

from __future__ import annotations

import cv2
import numpy as np


def estimate_partial_affine(input_rgb16: np.ndarray, target_rgb16: np.ndarray) -> tuple[np.ndarray, float]:
    if input_rgb16.dtype != np.uint16 or target_rgb16.dtype != np.uint16:
        raise TypeError("Alignment requires uint16 RGB arrays")

    def gray(array: np.ndarray) -> np.ndarray:
        rgb = array if array.dtype == np.uint16 else (array * 65535).astype(np.uint16)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    sift = cv2.SIFT_create()
    keypoints_a, descriptors_a = sift.detectAndCompute(gray(input_rgb16), None)
    keypoints_b, descriptors_b = sift.detectAndCompute(gray(target_rgb16), None)
    if descriptors_a is None or descriptors_b is None:
        raise RuntimeError("Not enough feature descriptors for alignment")

    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(descriptors_a, descriptors_b, k=2)
    good = [m for m, n in matches if m.distance < 0.75 * n.distance]
    if len(good) < 3:
        raise RuntimeError("Not enough reliable SIFT matches")

    points_a = np.float32([keypoints_a[m.queryIdx].pt for m in good])
    points_b = np.float32([keypoints_b[m.trainIdx].pt for m in good])
    transform, inliers = cv2.estimateAffinePartial2D(points_a, points_b, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if transform is None:
        raise RuntimeError("Affine alignment could not be estimated")
    ratio = float(inliers.sum()) / max(float(len(good)), 1.0)
    return transform, ratio


def validity_mask(shape: tuple[int, int], valid_fraction: float = 1.0) -> np.ndarray:
    mask = np.ones(shape, dtype=np.uint8)
    if not 0.0 <= valid_fraction <= 1.0:
        raise ValueError("valid_fraction must be in [0, 1]")
    return mask
