from __future__ import annotations
import torch
from torch import nn
class StableLoss(nn.Module):
    """Stable numeric training loss."""
    def forward(self, embeddings, labels=None):
        return torch.mean(embeddings.float() ** 2)
