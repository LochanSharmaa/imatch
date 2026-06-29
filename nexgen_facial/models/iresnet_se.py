"""IR-ResNet style face embedding network with optional SE blocks."""
from __future__ import annotations

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:  # pragma: no cover
    torch = None
    nn = object
    F = None


class SEModule(nn.Module):
    """Squeeze-and-excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1, bias=True)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1, bias=True)

    def forward(self, x):
        w = self.pool(x)
        w = F.relu(self.fc1(w), inplace=True)
        w = torch.sigmoid(self.fc2(w))
        return x * w


class IRSEBlock(nn.Module):
    """Improved residual block used in face-recognition backbones."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, use_se: bool = True) -> None:
        super().__init__()
        self.bn0 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.prelu = nn.PReLU(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SEModule(out_channels) if use_se else nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        shortcut = self.shortcut(x)
        out = self.bn0(x)
        out = self.conv1(out)
        out = self.bn1(out)
        out = self.prelu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.se(out)
        return out + shortcut


def _make_stage(in_channels: int, out_channels: int, blocks: int, stride: int, use_se: bool) -> nn.Sequential:
    layers = [IRSEBlock(in_channels, out_channels, stride=stride, use_se=use_se)]
    for _ in range(1, blocks):
        layers.append(IRSEBlock(out_channels, out_channels, stride=1, use_se=use_se))
    return nn.Sequential(*layers)


class IRResNetSE(nn.Module):
    """IR-ResNet-SE embedding network for 112x112 aligned face crops."""

    DEPTH_TO_BLOCKS = {
        50: (3, 4, 14, 3),
        100: (3, 13, 30, 3),
        152: (3, 8, 36, 3),
    }

    def __init__(self, depth: int = 100, embedding_dim: int = 512, dropout: float = 0.4, use_se: bool = True) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for IRResNetSE")
        super().__init__()
        if depth not in self.DEPTH_TO_BLOCKS:
            raise ValueError(f"Unsupported depth {depth}; choose one of {sorted(self.DEPTH_TO_BLOCKS)}")
        blocks = self.DEPTH_TO_BLOCKS[depth]
        self.input_layer = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.PReLU(64),
        )
        self.stage1 = _make_stage(64, 64, blocks[0], 2, use_se)
        self.stage2 = _make_stage(64, 128, blocks[1], 2, use_se)
        self.stage3 = _make_stage(128, 256, blocks[2], 2, use_se)
        self.stage4 = _make_stage(256, 512, blocks[3], 2, use_se)
        self.output_layer = nn.Sequential(
            nn.BatchNorm2d(512),
            nn.Dropout(p=dropout),
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )
        self.embedding_dim = embedding_dim

    def forward(self, x):
        x = self.input_layer(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.output_layer(x)
        return F.normalize(x, p=2, dim=1)


def iresnet100_se(embedding_dim: int = 512, dropout: float = 0.4) -> IRResNetSE:
    """Factory for the recommended 80M-scale baseline backbone."""
    return IRResNetSE(depth=100, embedding_dim=embedding_dim, dropout=dropout, use_se=True)
