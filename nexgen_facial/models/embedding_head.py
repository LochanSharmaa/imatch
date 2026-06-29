"""Face embedding projection head for NexGen Facial Engine.

Projects backbone features to a fixed-dimension L2-normalized embedding
space suitable for ArcFace / CosFace classification.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False
    logger.warning("PyTorch not available — EmbeddingHead cannot be instantiated")


class EmbeddingHead(nn.Module):
    """Projects backbone features to an L2-normalized embedding vector.

    Architecture:
        Linear(in_features → embedding_dim)
        BatchNorm1d(embedding_dim)
        Dropout(dropout)
        L2 Normalize

    The BatchNorm and Dropout layers follow the InsightFace / ArcFace
    convention for training stability at large scale.
    """

    def __init__(
        self,
        in_features: int,
        embedding_dim: int = 512,
        dropout: float = 0.4,
    ) -> None:
        if not _TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for EmbeddingHead")
        super().__init__()
        if in_features <= 0:
            raise ValueError(f"in_features must be positive, got {in_features}")
        if embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be positive, got {embedding_dim}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        self.in_features = in_features
        self.embedding_dim = embedding_dim

        self.fc = nn.Linear(in_features, embedding_dim, bias=False)
        self.bn = nn.BatchNorm1d(embedding_dim)
        self.drop = nn.Dropout(p=dropout)

        # Initialize weights
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.ones_(self.bn.weight)
        nn.init.zeros_(self.bn.bias)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """Forward pass.

        Args:
            x: Feature tensor of shape (batch_size, in_features).

        Returns:
            L2-normalized embedding of shape (batch_size, embedding_dim).
        """
        x = self.drop(x)
        x = self.fc(x)
        x = self.bn(x)
        x = F.normalize(x, p=2, dim=1)
        return x


def build_embedding_head(
    in_features: int,
    embedding_dim: int = 512,
    dropout: float = 0.4,
) -> "EmbeddingHead":
    """Factory function for EmbeddingHead.

    Args:
        in_features:   Dimension of the backbone output feature vector.
        embedding_dim: Target embedding dimension (default 512).
        dropout:       Dropout rate before the linear projection.

    Returns:
        EmbeddingHead module.
    """
    return EmbeddingHead(
        in_features=in_features,
        embedding_dim=embedding_dim,
        dropout=dropout,
    )
