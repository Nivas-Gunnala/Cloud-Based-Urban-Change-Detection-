"""Siamese U-Net architecture matching the saved five-class xBD checkpoint."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FeatureFusion(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.mode = "pre_post_abs"
        self.net = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
        difference = after - before
        absolute = torch.abs(difference)
        features = {
            "pre_post_abs": (before, after, absolute),
            "pre_post_signed": (before, after, difference),
            "abs_pre_post": (absolute, before, after),
            "post_pre_abs": (after, before, absolute),
            "pre_abs_post": (before, absolute, after),
        }
        if self.mode not in features:
            raise ValueError(f"Unsupported fusion order: {self.mode}")
        return self.net(torch.cat(features[self.mode], dim=1))


class SiameseDamageUNet(nn.Module):
    """Shared pre/post encoder with difference fusion and 5-class mask head."""

    num_classes = 5

    def __init__(self, fusion_mode: str = "pre_post_abs") -> None:
        super().__init__()
        self.enc1 = ConvBlock(3, 16)
        self.enc2 = ConvBlock(16, 32)
        self.enc3 = ConvBlock(32, 64)
        self.enc4 = ConvBlock(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.fuse1 = FeatureFusion(16)
        self.fuse2 = FeatureFusion(32)
        self.fuse3 = FeatureFusion(64)
        self.fuse4 = FeatureFusion(128)
        for fusion in (self.fuse1, self.fuse2, self.fuse3, self.fuse4):
            fusion.mode = fusion_mode
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(128, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(32, 16)
        self.head = nn.Conv2d(16, self.num_classes, kernel_size=1)

    def _encode(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x1 = self.enc1(x)
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))
        x4 = self.enc4(self.pool(x3))
        return x1, x2, x3, x4

    def forward(self, before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
        if before.shape != after.shape or before.ndim != 4 or before.shape[1] != 3:
            raise ValueError("Expected matching NCHW RGB pre- and post-disaster batches.")
        if before.shape[-2] % 8 or before.shape[-1] % 8:
            raise ValueError("Input height and width must be divisible by 8.")
        b1, b2, b3, b4 = self._encode(before)
        a1, a2, a3, a4 = self._encode(after)
        f1 = self.fuse1(b1, a1)
        f2 = self.fuse2(b2, a2)
        f3 = self.fuse3(b3, a3)
        f4 = self.fuse4(b4, a4)
        x = self.dec3(torch.cat((self.up3(f4), f3), dim=1))
        x = self.dec2(torch.cat((self.up2(x), f2), dim=1))
        x = self.dec1(torch.cat((self.up1(x), f1), dim=1))
        return self.head(x)


def load_segmentation_model(checkpoint: Path | str, device: torch.device) -> SiameseDamageUNet:
    model = SiameseDamageUNet()
    state = torch.load(Path(checkpoint), map_location=device, weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model
