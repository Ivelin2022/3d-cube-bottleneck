"""
Cube Bottleneck Networks
========================

Reference implementation of the architectures used in:
    "Compression as an Analytical Instrument:
     Detecting Sample Difficulty through Cube-Shaped Bottlenecks"
    Ivelin Likov, 2026.

This module provides two parameter-matched architectures:

    CubeBottleneckNet  -- 4 x 4 x 4 = 64 spatial bottleneck
    FlatBaselineNet    -- 64-dimensional flat bottleneck

Both expose `.get_bottleneck()` for post-hoc PCA analysis (see analysis.py).
"""

from __future__ import annotations
import torch
import torch.nn as nn


__all__ = ["CubeBottleneckNet", "FlatBaselineNet"]


class CubeBottleneckNet(nn.Module):
    """3-D cube-shaped bottleneck network.

    Parameters
    ----------
    num_classes : int
        Number of output classes.
    cube_size : int, default 4
        Side length of the cube; total bottleneck size is cube_size ** 3.
    in_channels : int, default 1
        Number of input channels (1 for MNIST/tabular, 3 for CIFAR).
    dropout : float, default 0.3
        Dropout rate in the classifier head.
    """

    def __init__(
        self,
        num_classes: int,
        cube_size: int = 4,
        in_channels: int = 1,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.cube_size = cube_size
        self.num_classes = num_classes

        # Encoder: convolutional feature extractor that ends with a cube_size^3 tensor
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((cube_size, cube_size)),
            nn.Conv2d(128, cube_size, kernel_size=1),
            nn.BatchNorm2d(cube_size), nn.ReLU(inplace=True),
        )

        bottleneck_size = cube_size ** 3
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(bottleneck_size, 128), nn.BatchNorm1d(128), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )
        self._bottleneck: torch.Tensor | None = None
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cube = self.encoder(x)
        self._bottleneck = cube.detach()
        return self.classifier(cube)

    def get_bottleneck(self) -> torch.Tensor | None:
        """Return the flattened (N, cube_size**3) bottleneck activations from the last forward pass."""
        if self._bottleneck is None:
            return None
        return self._bottleneck.view(self._bottleneck.size(0), -1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class FlatBaselineNet(nn.Module):
    """Flat-bottleneck baseline.

    Same bottleneck capacity (64 values by default) as CubeBottleneckNet,
    but with no spatial structure. Use this to isolate the effect of
    geometric shape from the effect of width.

    Parameters
    ----------
    num_classes : int
        Number of output classes.
    input_features : int, default 78
        Dimensionality of the flattened input (e.g. 784 for MNIST,
        78 for CICIDS2017, 42 for UNSW-NB15).
    bottleneck_size : int, default 64
        Number of neurons in the flat bottleneck.
    dropout : float, default 0.3
        Dropout rate.
    """

    def __init__(
        self,
        num_classes: int,
        input_features: int = 78,
        bottleneck_size: int = 64,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.bottleneck_size = bottleneck_size
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_features, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(128, bottleneck_size), nn.BatchNorm1d(bottleneck_size), nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Linear(bottleneck_size, 64), nn.BatchNorm1d(64), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )
        self._bottleneck: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bottleneck = self.encoder(x)
        self._bottleneck = bottleneck.detach()
        return self.classifier(bottleneck)

    def get_bottleneck(self) -> torch.Tensor | None:
        return self._bottleneck

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
