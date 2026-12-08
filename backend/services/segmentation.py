"""Paired-image damage-map inference for the experimental xBD U-Net."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from explainability.utils import get_device
from segmentation.model import SiameseDamageUNet, load_segmentation_model


CLASS_NAMES = ("background", "no-damage", "minor-damage", "major-damage", "destroyed")
CLASS_COLORS = {
    0: (0, 0, 0),
    1: (38, 166, 91),
    2: (245, 205, 66),
    3: (239, 139, 48),
    4: (220, 56, 61),
}
MEAN = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32)[:, None, None]
STD = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32)[:, None, None]


def _input_tensor(image: Image.Image, device: torch.device) -> torch.Tensor:
    resized = image.convert("RGB").resize((192, 192), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32).copy() / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    return ((tensor - MEAN) / STD).unsqueeze(0).to(device)


class DamageSegmentationService:
    def __init__(self, checkpoint: Path | str, device_name: str = "auto",
                 model: SiameseDamageUNet | None = None) -> None:
        self.device = get_device(device_name)
        self.model = model if model is not None else load_segmentation_model(checkpoint, self.device)
        self.model.eval()
        self._lock = threading.RLock()

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def predict(self, before: Image.Image, after: Image.Image) -> tuple[Image.Image, Image.Image, dict]:
        before_tensor = _input_tensor(before, self.device)
        after_tensor = _input_tensor(after, self.device)
        with self._lock, torch.inference_mode():
            probabilities = torch.softmax(self.model(before_tensor, after_tensor), dim=1)[0]
        class_map = probabilities.argmax(dim=0).to(torch.uint8).cpu().numpy()
        resized_after = after.convert("RGB")
        mask_small = Image.fromarray(class_map, mode="L")
        mask = mask_small.resize(resized_after.size, Image.Resampling.NEAREST)

        colors = np.zeros((192, 192, 3), dtype=np.uint8)
        for class_id, color in CLASS_COLORS.items():
            colors[class_map == class_id] = color
        alpha = np.where(class_map == 0, 0, 135).astype(np.uint8)
        colored = Image.fromarray(np.dstack((colors, alpha)), mode="RGBA")
        colored = colored.resize(resized_after.size, Image.Resampling.NEAREST)
        overlay = Image.alpha_composite(resized_after.convert("RGBA"), colored)

        counts = np.bincount(class_map.reshape(-1), minlength=len(CLASS_NAMES))
        foreground = int(counts[1:].sum())
        percentages = {
            CLASS_NAMES[i]: (100.0 * int(counts[i]) / foreground if foreground else 0.0)
            for i in range(1, len(CLASS_NAMES))
        }
        confidence_by_class = {}
        for class_id in range(1, len(CLASS_NAMES)):
            pixels = class_map == class_id
            confidence_by_class[CLASS_NAMES[class_id]] = (
                float(probabilities[class_id][torch.from_numpy(pixels).to(self.device)].mean().item())
                if pixels.any() else 0.0
            )
        summary = {
            "class_percentages_of_predicted_building_pixels": percentages,
            "mean_score_by_predicted_class": confidence_by_class,
            "legend": [{"class_id": i, "name": CLASS_NAMES[i], "color": f"#{CLASS_COLORS[i][0]:02x}{CLASS_COLORS[i][1]:02x}{CLASS_COLORS[i][2]:02x}"}
                       for i in range(1, len(CLASS_NAMES))],
            "output_size": [resized_after.width, resized_after.height],
        }
        return mask, overlay.convert("RGB"), summary
