"""CosFace classification head for large-scale face recognition training.

CosFace adds a cosine margin (m) to the target logit:
    logit_target = scale * (cos(θ) - margin)

Reference: Wang et al., "CosFace: Large Margin Cosine Loss for Deep Face Recognition", CVPR 2018.
"""
from __future__ import annotations

import logging
import math
from typing import Optional

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False
    logger.warning("PyTorch not available — CosFaceHead cannot be instantiated")


class CosFaceHead(nn.Module):
    """CosFace large margin cosine loss head.

    Computes scaled cosine logits with a subtracted margin on the target class.
    Numerically stable: cosine values are clamped to [-1+ε, 1-ε].

    Args:
        embedding_dim: Dimension of input embedding vectors.
        num_classes:   Number of identity classes.
        scale:         Feature scale (s). Typical: 64.
        margin:        Cosine margin (m). Typical: 0.35.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_classes: int,
        scale: float = 64.0,
        margin: float = 0.35,
    ) -> None:
        if not _TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for CosFaceHead")
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be positive, got {embedding_dim}")
        if num_classes <= 1:
            raise ValueError(f"num_classes must be > 1, got {num_classes}")
        if scale <= 0:
            raise ValueError(f"scale must be positive, got {scale}")
        if not 0.0 <= margin < 1.0:
            raise ValueError(f"margin must be in [0, 1), got {margin}")

        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.scale = float(scale)
        self.margin = float(margin)

        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(
        self,
        embeddings: "torch.Tensor",
        labels: "torch.Tensor",
    ) -> "torch.Tensor":
        """Compute CosFace logits.

        Args:
            embeddings: L2-normalized embedding tensor of shape (N, embedding_dim).
            labels:     Long tensor of ground-truth class labels of shape (N,).

        Returns:
            Scaled logit tensor of shape (N, num_classes).
        """
        # L2 normalize both embeddings and weight vectors
        emb_norm = F.normalize(embeddings, p=2, dim=1)
        w_norm = F.normalize(self.weight, p=2, dim=1)

        # Cosine similarity: (N, num_classes)
        cosine = F.linear(emb_norm, w_norm).clamp(-1.0 + 1e-7, 1.0 - 1e-7)

        # Subtract margin from target logit only
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)
        logits = cosine - one_hot * self.margin

        return logits * self.scale
