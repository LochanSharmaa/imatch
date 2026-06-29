from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
class FaceEmbeddingModel(nn.Module):
    """Compact L2-normalized face embedding model."""
    def __init__(self, embedding_dim:int=512, in_channels:int=3):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(in_channels,32,3,2,1),nn.ReLU(),nn.Conv2d(32,64,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(64,embedding_dim))
    def forward(self,x): return F.normalize(self.net(x),p=2,dim=1)
