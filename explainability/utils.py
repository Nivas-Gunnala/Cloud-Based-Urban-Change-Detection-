"""Model loading and input preprocessing for the trained five-layer CNN."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
import numpy as np
from PIL import Image
from torch import nn


CLASS_NAMES: tuple[str, ...] = ("no-damage", "minor-damage", "major-damage", "destroyed")
IMAGE_SIZE = 160
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DamageCNN(nn.Module):
    """Architecture copied from xBD_AID_5Layer_CNN_FAST.ipynb."""

    def __init__(self, num_classes: int = 4, dropout: float = 0.5) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=False), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=False), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=False), nn.MaxPool2d(2),
            nn.Conv2d(128, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192), nn.ReLU(inplace=False), nn.MaxPool2d(2),
            nn.Conv2d(192, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(inplace=False), nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(256, 512), nn.ReLU(inplace=False), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.ReLU(inplace=False), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(inplace=False), nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(torch.flatten(x, 1))


def get_device(requested: str = "auto") -> torch.device:
    """Select the requested device, falling back to CPU for auto mode."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this Python environment.")
    return device


def load_model(checkpoint: Path | str, device: torch.device) -> DamageCNN:
    """Load the saved state dictionary without changing or retraining it."""
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint}")
    model = DamageCNN(num_classes=len(CLASS_NAMES))
    try:
        state = torch.load(checkpoint, map_location=device, weights_only=True)
    except TypeError:  # Compatibility with older PyTorch releases.
        state = torch.load(checkpoint, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError("Expected a model state dictionary in the checkpoint.")
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


def prepare_image(image: Image.Image, device: torch.device) -> torch.Tensor:
    """Match Resize((160, 160)), ToTensor, and ImageNet Normalize from training."""
    resized = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    mean = torch.tensor(IMAGENET_MEAN, dtype=tensor.dtype)[:, None, None]
    std = torch.tensor(IMAGENET_STD, dtype=tensor.dtype)[:, None, None]
    return ((tensor - mean) / std).unsqueeze(0).to(device)


def class_name(index: int, names: Sequence[str] = CLASS_NAMES) -> str:
    if index < 0 or index >= len(names):
        raise IndexError(f"Class index {index} is outside the configured class mapping.")
    return names[index]
