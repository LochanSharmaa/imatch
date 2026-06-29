"""Model factory for NexGen Facial Engine.

Builds backbone models from config. Handles checkpoint loading safely
with shape mismatch detection, optional hash verification, and
torch.compile support.
"""
from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False
    logger.warning("PyTorch not available — model factory cannot build models")


class ModelFactoryError(Exception):
    """Raised when model building or checkpoint loading fails."""


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _get_device(device_str: str) -> "torch.device":
    """Parse device string and validate availability."""
    if not _TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required")
    if device_str == "cuda":
        if not torch.cuda.is_available():
            logger.warning("CUDA requested but not available — falling back to CPU")
            return torch.device("cpu")
        return torch.device("cuda")
    if device_str.startswith("cuda:"):
        idx = int(device_str.split(":")[1])
        if not torch.cuda.is_available() or idx >= torch.cuda.device_count():
            raise ModelFactoryError(
                f"CUDA device {device_str} is not available "
                f"(available: {torch.cuda.device_count()} GPUs)"
            )
        return torch.device(device_str)
    return torch.device("cpu")


def _build_backbone(backbone_name: str, embedding_dim: int, dropout: float) -> "nn.Module":
    """Instantiate a backbone model by name."""
    name = backbone_name.lower().replace("-", "_")
    if name in ("iresnet50_se", "iresnet50"):
        from models.iresnet_se import IRResNetSE
        return IRResNetSE(depth=50, embedding_dim=embedding_dim, dropout=dropout, use_se=True)
    if name in ("iresnet100_se", "iresnet100"):
        from models.iresnet_se import IRResNetSE
        return IRResNetSE(depth=100, embedding_dim=embedding_dim, dropout=dropout, use_se=True)
    if name in ("iresnet200_se", "iresnet200", "iresnet152_se"):
        from models.iresnet_se import IRResNetSE
        return IRResNetSE(depth=152, embedding_dim=embedding_dim, dropout=dropout, use_se=True)
    raise ModelFactoryError(
        f"Unknown backbone: '{backbone_name}'. "
        f"Supported: iresnet50_se, iresnet100_se, iresnet200_se"
    )


def build_model(config: dict[str, Any]) -> tuple["nn.Module", "torch.device"]:
    """Build a face recognition model from a configuration dict.

    Args:
        config: Dictionary containing model configuration. Expected keys:
            model.backbone      — e.g. "iresnet100_se"
            model.embedding_dim — e.g. 512
            model.dropout       — e.g. 0.4
            model.device        — e.g. "cuda" or "cpu"
            model.compile_model — bool, whether to use torch.compile
            model.channels_last — bool, use channels-last memory format

    Returns:
        (model, device) tuple.

    Raises:
        ModelFactoryError: If configuration is invalid.
    """
    if not _TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required for build_model")

    model_cfg = config.get("model", config)
    backbone_name = str(model_cfg.get("backbone", "iresnet100_se"))
    embedding_dim = int(model_cfg.get("embedding_dim", 512))
    dropout = float(model_cfg.get("dropout", 0.4))
    device_str = str(model_cfg.get("device", "cpu"))
    use_compile = bool(model_cfg.get("compile_model", False))
    channels_last = bool(model_cfg.get("channels_last", True))

    device = _get_device(device_str)
    logger.info("Building model: %s  emb=%d  device=%s", backbone_name, embedding_dim, device)

    model = _build_backbone(backbone_name, embedding_dim, dropout)
    model = model.to(device)

    if channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
        logger.info("Using channels-last memory format for CUDA")

    if use_compile:
        if hasattr(torch, "compile"):
            model = torch.compile(model)
            logger.info("torch.compile applied to model")
        else:
            logger.warning("torch.compile not available in this PyTorch version — skipping")

    total_params = sum(p.numel() for p in model.parameters())
    logger.info("Model built: %.2fM parameters", total_params / 1e6)
    return model, device


def load_checkpoint(
    model: "nn.Module",
    checkpoint_path: str | Path,
    strict: bool = True,
    expected_sha256: Optional[str] = None,
    device: Optional["torch.device"] = None,
) -> dict[str, Any]:
    """Load a checkpoint into a model with safety checks.

    Args:
        model:           The model to load weights into.
        checkpoint_path: Path to the .pt checkpoint file.
        strict:          If True, raise on shape mismatches (recommended).
        expected_sha256: Optional expected SHA-256 hex digest for verification.
        device:          Target device for weight loading.

    Returns:
        The full checkpoint dict (model_state excluded from return).

    Raises:
        ModelFactoryError: On missing file, hash mismatch, or shape mismatch.
    """
    if not _TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required")

    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise ModelFactoryError(f"Checkpoint not found: {ckpt_path}")

    # Verify checkpoint hash before loading
    if expected_sha256:
        actual_hash = _sha256_file(ckpt_path)
        if actual_hash != expected_sha256.lower():
            raise ModelFactoryError(
                f"Checkpoint hash mismatch!\n"
                f"  Expected: {expected_sha256}\n"
                f"  Got:      {actual_hash}\n"
                f"  File:     {ckpt_path}\n"
                "Do not use this checkpoint — it may be corrupted or tampered with."
            )
        logger.info("Checkpoint hash verified: %s", actual_hash[:12] + "...")

    map_location = device if device is not None else "cpu"
    logger.info("Loading checkpoint: %s", ckpt_path)
    try:
        checkpoint = torch.load(str(ckpt_path), map_location=map_location, weights_only=False)
    except Exception as exc:
        raise ModelFactoryError(f"Failed to load checkpoint {ckpt_path}: {exc}") from exc

    # Extract model state dict
    state_dict = checkpoint.get("model_state", checkpoint)
    if not isinstance(state_dict, dict):
        raise ModelFactoryError(
            f"Checkpoint does not contain a valid state dict at key 'model_state'"
        )

    # Strip 'module.' prefix from DDP checkpoints
    cleaned: dict[str, Any] = {}
    for k, v in state_dict.items():
        cleaned[k.removeprefix("module.")] = v

    # Check for shape mismatches before loading
    model_state = model.state_dict()
    mismatches: list[str] = []
    for key, param in cleaned.items():
        if key in model_state:
            if model_state[key].shape != param.shape:
                mismatches.append(
                    f"  {key}: model={model_state[key].shape} ckpt={param.shape}"
                )
    if mismatches:
        msg = "Shape mismatches detected in checkpoint:\n" + "\n".join(mismatches)
        if strict:
            raise ModelFactoryError(msg)
        logger.warning(msg)

    missing_keys, unexpected_keys = model.load_state_dict(cleaned, strict=strict)
    if missing_keys:
        logger.warning("Checkpoint missing keys: %s", missing_keys)
    if unexpected_keys:
        logger.warning("Checkpoint unexpected keys: %s", unexpected_keys)

    epoch = checkpoint.get("epoch", "unknown")
    step = checkpoint.get("global_step", "unknown")
    logger.info("Checkpoint loaded: epoch=%s step=%s", epoch, step)
    return {k: v for k, v in checkpoint.items() if k != "model_state"}
