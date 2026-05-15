"""Cube bottleneck method — reference implementation."""

from .models import CubeBottleneckNet, FlatBaselineNet
from .analysis import (
    compute_difficulty,
    compute_pca,
    pearson_with_difficulty,
    cohen_d_correct_vs_incorrect,
    fisher_ratio,
    analyse_bottleneck,
    PCResult,
)

__version__ = "1.0.0"
__all__ = [
    "CubeBottleneckNet",
    "FlatBaselineNet",
    "compute_difficulty",
    "compute_pca",
    "pearson_with_difficulty",
    "cohen_d_correct_vs_incorrect",
    "fisher_ratio",
    "analyse_bottleneck",
    "PCResult",
]
