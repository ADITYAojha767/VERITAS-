"""Compact LCNN-ResNet hybrid classifier for VERITAS acoustic & phase feature maps."""

from __future__ import annotations

import torch
import torch.nn as nn


class MaxFeatureMap2d(nn.Module):
    """Max-Feature-Map (MFM) activation splitting channels in half and taking elementwise max."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels * 2,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.bn(self.conv(x))
        a, b = torch.chunk(out, 2, dim=1)
        return torch.maximum(a, b)


class LCNNResidualBlock(nn.Module):
    """Residual block using dual MFM convolutional layers."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = MaxFeatureMap2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.conv2 = MaxFeatureMap2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        if in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.conv1(x)
        out = self.conv2(out)
        return out + residual


class LCNNResNet(nn.Module):
    """Compact LCNN-ResNet classifier for 2D (LFCC + CQCC + MGD) window feature maps.

    Expects input of shape (batch, time_frames, feature_dim) or (batch, 1, time_frames, feature_dim).
    """

    def __init__(
        self,
        feature_dim: int = 60,
        num_classes: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_classes = num_classes

        # Stored normalization stats make exported ONNX graphs self-contained.
        self.register_buffer("feature_mean", torch.zeros(1, 1, 1, feature_dim, dtype=torch.float32))
        self.register_buffer("feature_std", torch.ones(1, 1, 1, feature_dim, dtype=torch.float32))

        self.stem = MaxFeatureMap2d(1, 16, kernel_size=5, stride=1, padding=2)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.block1 = LCNNResidualBlock(16, 32)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.block2 = LCNNResidualBlock(32, 64)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.block3 = LCNNResidualBlock(64, 64)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_classes),
        )

    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """Store per-feature mean and std buffers for inference-time standardization."""
        safe_std = torch.clamp(std, min=1e-5)
        self.feature_mean.copy_(mean.view(1, 1, 1, self.feature_dim))
        self.feature_std.copy_(safe_std.view(1, 1, 1, self.feature_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = (x - self.feature_mean) / self.feature_std
        x = self.stem(x)
        x = self.pool1(x)
        x = self.block1(x)
        x = self.pool2(x)
        x = self.block2(x)
        x = self.pool3(x)
        x = self.block3(x)
        x = self.global_pool(x)
        return self.classifier(x)
