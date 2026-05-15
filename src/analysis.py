"""
Core Analysis: PCA on Bottleneck Activations
=============================================

Implements the three statistics from the paper:

    Pearson r           -- linear correlation of PC vs. difficulty (eq. 7)
    Cohen's d           -- effect size, correct vs. incorrect (eq. 8)
    Fisher ratio F      -- between-class / within-class variance (eq. 9)

Reference:
    Likov, I. (2026). Compression as an Analytical Instrument:
    Detecting Sample Difficulty through Cube-Shaped Bottlenecks.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.decomposition import PCA


__all__ = [
    "compute_difficulty",
    "compute_pca",
    "pearson_with_difficulty",
    "cohen_d_correct_vs_incorrect",
    "fisher_ratio",
    "analyse_bottleneck",
    "PCResult",
]


# ---------------------------------------------------------------------------
# Difficulty score (eq. 4 in the paper)
# ---------------------------------------------------------------------------

def compute_difficulty(logits: torch.Tensor) -> np.ndarray:
    """Continuous per-sample difficulty: d_i = 1 - max softmax(logits_i).

    Parameters
    ----------
    logits : torch.Tensor of shape (N, C)
        Raw classifier logits.

    Returns
    -------
    np.ndarray of shape (N,)
        Difficulty scores in [0, (C - 1) / C].
    """
    probs = F.softmax(logits, dim=1)
    confidence, _ = probs.max(dim=1)
    return (1.0 - confidence).detach().cpu().numpy()


# ---------------------------------------------------------------------------
# PCA on bottleneck activations (eqs. 5-6)
# ---------------------------------------------------------------------------

def compute_pca(bottleneck: np.ndarray, n_components: int = 5):
    """PCA on bottleneck activations.

    Parameters
    ----------
    bottleneck : np.ndarray of shape (N, D)
        Bottleneck activations (flattened to D = cube_size ** 3 = 64).
    n_components : int, default 5
        Number of principal components to retain.

    Returns
    -------
    pc_scores : np.ndarray of shape (N, n_components)
        Principal-component scores.
    pca : sklearn.decomposition.PCA
        The fitted PCA estimator (use `.explained_variance_ratio_` etc.).
    """
    pca = PCA(n_components=n_components)
    pc_scores = pca.fit_transform(bottleneck)
    return pc_scores, pca


# ---------------------------------------------------------------------------
# Per-PC statistics (eqs. 7, 8, 9)
# ---------------------------------------------------------------------------

def pearson_with_difficulty(pc_score: np.ndarray, difficulty: np.ndarray) -> tuple[float, float]:
    """Pearson r between a single PC and the difficulty score (eq. 7)."""
    r, p = stats.pearsonr(pc_score, difficulty)
    return float(r), float(p)


def cohen_d_correct_vs_incorrect(
    pc_score: np.ndarray, correct_mask: np.ndarray
) -> float:
    """Cohen's d between correctly and incorrectly classified samples (eq. 8).

    Returns 0.0 when one of the groups is empty.
    """
    pos = pc_score[correct_mask]
    neg = pc_score[~correct_mask]
    if len(pos) < 2 or len(neg) < 2:
        return 0.0
    pooled_var = (
        (len(pos) - 1) * pos.var(ddof=1) + (len(neg) - 1) * neg.var(ddof=1)
    ) / (len(pos) + len(neg) - 2)
    if pooled_var <= 0:
        return 0.0
    return float((pos.mean() - neg.mean()) / np.sqrt(pooled_var))


def fisher_ratio(pc_score: np.ndarray, labels: np.ndarray) -> float:
    """Fisher discriminant ratio across class labels (eq. 9).

    F > 1: classes separate along this PC.
    F < 1: classes overlap along this PC.
    """
    grand_mean = pc_score.mean()
    between, within = 0.0, 0.0
    for c in np.unique(labels):
        in_class = pc_score[labels == c]
        if len(in_class) == 0:
            continue
        between += len(in_class) * (in_class.mean() - grand_mean) ** 2
        within += ((in_class - in_class.mean()) ** 2).sum()
    if within <= 0:
        return float("inf")
    return float(between / within)


# ---------------------------------------------------------------------------
# Convenience wrapper: full per-PC analysis
# ---------------------------------------------------------------------------

@dataclass
class PCResult:
    pc: int
    pearson_r: float
    pearson_p: float
    cohen_d: float
    fisher_F: float
    explained_variance_ratio: float


def analyse_bottleneck(
    bottleneck: np.ndarray,
    logits: torch.Tensor,
    labels: np.ndarray,
    n_components: int = 5,
) -> List[PCResult]:
    """Run the full per-PC analysis.

    Parameters
    ----------
    bottleneck : np.ndarray of shape (N, D)
    logits : torch.Tensor of shape (N, C)
    labels : np.ndarray of shape (N,)  -- ground-truth class labels
    n_components : int, default 5

    Returns
    -------
    List[PCResult]
        One PCResult per principal component.
    """
    difficulty = compute_difficulty(logits)
    predictions = logits.argmax(dim=1).detach().cpu().numpy()
    correct = (predictions == labels)

    pc_scores, pca = compute_pca(bottleneck, n_components=n_components)

    results: List[PCResult] = []
    for k in range(n_components):
        score = pc_scores[:, k]
        r, p = pearson_with_difficulty(score, difficulty)
        d = cohen_d_correct_vs_incorrect(score, correct)
        F_ = fisher_ratio(score, labels)
        results.append(PCResult(
            pc=k + 1,
            pearson_r=r,
            pearson_p=p,
            cohen_d=d,
            fisher_F=F_,
            explained_variance_ratio=float(pca.explained_variance_ratio_[k]),
        ))
    return results
