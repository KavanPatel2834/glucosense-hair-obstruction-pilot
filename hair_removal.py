"""Hair detection and OpenCV Telea inpainting for RGB skin images."""

from __future__ import annotations

import cv2
import numpy as np


def generate_hair_mask(
    image: np.ndarray,
    blackhat_kernel_size: int = 17,
    dilation_size: int = 3,
) -> np.ndarray:
    """Detect dark, thin hair-like structures in a three-channel RGB image.

    A Black-Hat transform estimates local skin illumination; Otsu thresholding
    then selects the dark structures that stand out from that background.
    """
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be an RGB uint8 array with three channels")
    if blackhat_kernel_size < 3 or blackhat_kernel_size % 2 == 0:
        raise ValueError("blackhat_kernel_size must be an odd integer of at least 3")
    if dilation_size < 1 or dilation_size % 2 == 0:
        raise ValueError("dilation_size must be a positive odd integer")

    grayscale = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    grayscale = cv2.GaussianBlur(grayscale, (3, 3), 0)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (blackhat_kernel_size, blackhat_kernel_size)
    )
    blackhat = cv2.morphologyEx(grayscale, cv2.MORPH_BLACKHAT, kernel)
    _, mask = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if dilation_size > 1:
        dilation_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (dilation_size, dilation_size)
        )
        mask = cv2.dilate(mask, dilation_kernel, iterations=1)
    return mask


def apply_inpainting(image: np.ndarray, mask: np.ndarray, radius: float = 3.0) -> np.ndarray:
    """Replace masked pixels using OpenCV's Telea inpainting method."""
    if mask.shape != image.shape[:2]:
        raise ValueError("mask must have the same height and width as image")
    binary_mask = np.where(mask > 0, 255, 0).astype(np.uint8)
    return cv2.inpaint(image, binary_mask, radius, cv2.INPAINT_TELEA)
