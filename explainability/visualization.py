"""Create readable heatmaps and overlays from normalized Grad-CAM arrays."""

from __future__ import annotations

import numpy as np
from PIL import Image


def make_heatmap(original: Image.Image, cam: np.ndarray) -> Image.Image:
    """Resize and colorize a [0, 1] CAM using OpenCV's JET palette."""
    import cv2

    rgb = np.asarray(original.convert("RGB"))
    resized = cv2.resize(np.asarray(cam, dtype=np.float32), (rgb.shape[1], rgb.shape[0]))
    gray = np.uint8(np.clip(resized, 0.0, 1.0) * 255)
    return Image.fromarray(cv2.cvtColor(cv2.applyColorMap(gray, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB))


def make_overlay(original: Image.Image, heatmap: Image.Image, alpha: float = 0.42) -> Image.Image:
    """Blend a Grad-CAM heatmap with the original RGB image."""
    return Image.blend(original.convert("RGB"), heatmap.convert("RGB"), alpha)
