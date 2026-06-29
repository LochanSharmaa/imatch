"""Batch-hard triplet loss for face recognition training.

Mines the hardest positive and hardest negative pair within each batch.
Operates on L2-normalized embeddings using Euclidean distance.

Reference: Hermans et al., "In Defense of the Triplet Loss for Person Re-Identification", 2017.
"""
from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False
    logger.warning("PyTorch not available — TripletLoss cannot be instantiated")


def _pairwise_euclidean_distances(embeddings: "torch.Tensor") -> "torch.Tensor":
    """Compute the N×N pairwise squared Euclidean distance matrix.

    For L2-normalized embeddings, ||a - b||^2 = 2 - 2 * cos(a, b).

    Args:
        embeddings: Tensor of shape (N, D), expected to be L2-normalized.

    Returns:
        Distance matrix of shape (N, N), non-negative.
    """
    # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a·b
    dot = torch.mm(embeddings, embeddings.t())
    sq_norm = torch.diagonal(dot)
    dist = sq_norm.unsqueeze(1) - 2.0 * dot + sq_norm.unsqueeze(0)
    # Clamp to prevent negative values from floating point errors
    dist = dist.clamp(min=0.0)
    return dist


def _batch_hard_triplet_mask(labels: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
    """Create masks for valid anchor-positive and anchor-negative pairs.

    Args:
        labels: Long tensor of shape (N,).

    Returns:
        (positive_mask, negative_mask) — boolean tensors of shape (N, N).
    """
    # Positive: same label, but not same index
    labels_equal = labels.unsqueeze(0) == labels.unsqueeze(1)
    not_same_index = ~torch.eye(labels.size(0), dtype=torch.bool, device=labels.device)
    positive_mask = labels_equal & not_same_index

    # Negative: different label
    negative_mask = ~labels_equal
    return positive_mask, negative_mask


class BatchHardTripletLoss(nn.Module):
    """Batch-hard triplet loss with semi-hard mining option.

    For each anchor in the batch:
        - Hard positive: the same-identity example furthest from the anchor.
        - Hard negative: the different-identity example closest to the anchor.

    Args:
        margin:     Triplet margin. Use 0.0 for soft-plus variant.
        soft_plus:  If True, use log(1 + exp(dist_pos - dist_neg)) instead of max(0, ...).
        normalize:  If True, L2-normalize embeddings before computing distances.
    """

    def __init__(
        self,
        margin: float = 0.3,
        soft_plus: bool = False,
        normalize: bool = True,
    ) -> None:
        if not _TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for BatchHardTripletLoss")
        super().__init__()
        self.margin = float(margin)
        self.soft_plus = bool(soft_plus)
        self.normalize = bool(normalize)

    def forward(
        self,
        embeddings: "torch.Tensor",
        labels: "torch.Tensor",
    ) -> tuple["torch.Tensor", dict[str, float]]:
        """Compute batch-hard triplet loss.

        Args:
            embeddings: Embedding tensor of shape (N, D).
            labels:     Long tensor of shape (N,) — integer class labels.

        Returns:
            (loss, info_dict) where info_dict contains:
                'triplet_loss'    — scalar loss value
                'mean_pos_dist'   — mean positive pair distance
                'mean_neg_dist'   — mean negative pair distance
                'num_valid_anchors' — number of anchors with valid triplets
        """
        if self.normalize:
            embeddings = F.normalize(embeddings, p=2, dim=1)

        dist_matrix = _pairwise_euclidean_distances(embeddings)
        positive_mask, negative_mask = _batch_hard_triplet_mask(labels)

        # Hard positive: max distance among valid positives
        # Mask invalid positions with very small value so max picks a valid one
        pos_dist = dist_matrix * positive_mask.float()
        hard_positive = pos_dist.max(dim=1).values  # (N,)

        # Hard negative: min distance among valid negatives
        # Mask invalid positions with very large value so min picks a valid one
        large_val = dist_matrix.max().detach() + 1.0
        neg_dist = dist_matrix + large_val * (~negative_mask).float()
        hard_negative = neg_dist.min(dim=1).values  # (N,)

        # Only use anchors that have at least one valid positive
        valid_anchors = positive_mask.any(dim=1) & negative_mask.any(dim=1)
        num_valid = valid_anchors.sum().item()

        if num_valid == 0:
            loss = torch.tensor(0.0, device=embeddings.device, requires_grad=True)
            return loss, {
                "triplet_loss": 0.0,
                "mean_pos_dist": 0.0,
                "mean_neg_dist": 0.0,
                "num_valid_anchors": 0,
            }

        hp = hard_positive[valid_anchors]
        hn = hard_negative[valid_anchors]

        if self.soft_plus:
            raw = torch.log1p(torch.exp(hp - hn))
        else:
            raw = F.relu(hp - hn + self.margin)

        loss = raw.mean()
        return loss, {
            "triplet_loss": float(loss.detach().cpu()),
            "mean_pos_dist": float(hp.mean().detach().cpu()),
            "mean_neg_dist": float(hn.mean().detach().cpu()),
            "num_valid_anchors": int(num_valid),
        }
