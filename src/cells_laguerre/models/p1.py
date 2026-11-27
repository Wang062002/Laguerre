"""Minimal multi-head network for the controlled P1 overfit experiment."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .unet import ConvBlock, UpBlock


class P1MultiHeadUNet(nn.Module):
    """Predict foreground, centres, log-area and a small pixel embedding."""

    def __init__(self, in_channels: int = 3, base: int = 16, embedding_dim: int = 4) -> None:
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(base * 4, base * 8)
        self.up3 = UpBlock(base * 8, base * 4, base * 4)
        self.up2 = UpBlock(base * 4, base * 2, base * 2)
        self.up1 = UpBlock(base * 2, base, base)
        self.foreground_head = nn.Conv2d(base, 1, 1)
        self.center_head = nn.Conv2d(base, 1, 1)
        self.log_area_head = nn.Conv2d(base, 1, 1)
        self.embedding_head = nn.Conv2d(base, embedding_dim, 1)

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        x1 = self.enc1(image)
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))
        x4 = self.bottleneck(self.pool(x3))
        features = self.up3(x4, x3)
        features = self.up2(features, x2)
        features = self.up1(features, x1)
        return {
            "foreground": self.foreground_head(features)[:, 0],
            "center": self.center_head(features)[:, 0],
            "log_area_normalized": self.log_area_head(features)[:, 0],
            "embedding": F.normalize(self.embedding_head(features), dim=1, eps=1e-6),
        }
