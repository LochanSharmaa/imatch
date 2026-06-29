"""Combined ArcFace + Triplet loss for face recognition training.

Combines the ArcFace classification loss with an optional batch-hard
triplet loss. The combined loss provides both discriminative class
boundaries (ArcFace) and metric learning (triplet).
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
    logger.warning("PyTorch not available — CombinedFaceLoss cannot be instantiated")


class CombinedFaceLoss(nn.Module):
    """ArcFace classification loss + optional batch-hard triplet loss.

    Total loss:
        L_total = L_arcface + triplet_weight * L_triplet

    Args:
        arcface_head:    ArcMarginProduct or CosFaceHead module.
        num_classes:     Number of identity classes (for cross-entropy).
        triplet_weight:  Weight for the triplet component (0.0 = ArcFace only).
        triplet_margin:  Margin for the batch-hard triplet loss.
        label_smoothing: Label smoothing for cross-entropy (0.0 = off).
    """

    def __init__(
        self,
        arcface_head: "nn.Module",
        num_classes: int,
        triplet_weight: float = 0.1,
        triplet_margin: float = 0.3,
        label_smoothing: float = 0.0,
    ) -> None:
        if not _TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for CombinedFaceLoss")
        super().__init__()
        if triplet_weight < 0.0:
            raise ValueError(f"triplet_weight must be non-negative, got {triplet_weight}")
        if label_smoothing < 0.0 or label_smoothing >= 1.0:
            raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")

        self.arcface_head = arcface_head
        self.num_classes = num_classes
        self.triplet_weight = float(triplet_weight)
        self.label_smoothing = float(label_smoothing)
        self.use_triplet = triplet_weight > 0.0

        if self.use_triplet:
            from losses.triplet import BatchHardTripletLoss
            self.triplet_loss = BatchHardTripletLoss(margin=triplet_margin, normalize=True)

    def forward(
        self,
        embeddings: "torch.Tensor",
        labels: "torch.Tensor",
    ) -> tuple["torch.Tensor", dict[str, float]]:
        """Compute combined loss.

        Args:
            embeddings: L2-normalized embedding tensor of shape (N, D).
            labels:     Long tensor of ground-truth class labels of shape (N,).

        Returns:
            (total_loss, component_dict) where component_dict contains:
                'arcface_loss'    — ArcFace cross-entropy loss
                'triplet_loss'    — Triplet loss (0.0 if disabled)
                'total_loss'      — Weighted sum
                'num_valid_anchors' — Number of valid triplet anchors
        """
        # ArcFace logits
        logits = self.arcface_head(embeddings, labels)
        arcface_loss = F.cross_entropy(
            logits,
            labels.long(),
            label_smoothing=self.label_smoothing,
        )

        triplet_loss_val = 0.0
        num_valid = 0

        if self.use_triplet:
            triplet_loss_tensor, triplet_info = self.triplet_loss(embeddings, labels)
            triplet_loss_val = triplet_info["triplet_loss"]
            num_valid = triplet_info["num_valid_anchors"]
            total_loss = arcface_loss + self.triplet_weight * triplet_loss_tensor
        else:
            total_loss = arcface_loss

        return total_loss, {
            "arcface_loss": float(arcface_loss.detach().cpu()),
            "triplet_loss": triplet_loss_val,
            "total_loss": float(total_loss.detach().cpu()),
            "num_valid_anchors": num_valid,
        }
