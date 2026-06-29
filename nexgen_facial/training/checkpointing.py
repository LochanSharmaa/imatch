"""Checkpoint save/load with SHA-256 integrity verification.

Every checkpoint:
- Contains model state, classifier state, optimizer, scaler, epoch, step, config.
- Is saved atomically via a .tmp rename.
- Has its SHA-256 hash saved alongside it.
- Enforces the safe-use notice in the payload.
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_SAFE_USE_NOTICE: str = (
    "This checkpoint is for authorized consent-based 1:1 verification "
    "and enrolled-gallery matching only. Not for public surveillance."
)

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_checkpoint(
    output_dir: Path,
    step: int,
    epoch: int,
    model: "torch.nn.Module",
    classifier: "torch.nn.Module",
    optimizer: "torch.optim.Optimizer",
    scaler: Optional[Any],
    config: dict[str, Any],
    rank: int,
    is_best: bool = False,
) -> Optional[str]:
    """Save a training checkpoint atomically with SHA-256 integrity hash.

    Only the main process (rank 0) writes files.

    Args:
        output_dir:  Directory to save checkpoints.
        step:        Global training step number.
        epoch:       Current epoch number.
        model:       Backbone model (may be DDP-wrapped).
        classifier:  Classification head (may be DDP-wrapped).
        optimizer:   Optimizer.
        scaler:      AMP GradScaler (may be None).
        config:      Full training config dict (snapshot).
        rank:        DDP rank (only rank 0 writes).
        is_best:     If True, also copy to checkpoints/best.pt.

    Returns:
        Path to the saved checkpoint (str), or None if not main process.
    """
    if rank != 0:
        return None
    if not _TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required for checkpointing")

    output_dir.mkdir(parents=True, exist_ok=True)

    def _unwrap(m: "torch.nn.Module") -> "torch.nn.Module":
        return m.module if hasattr(m, "module") else m

    payload = {
        "epoch": epoch,
        "global_step": step,
        "model_state": _unwrap(model).state_dict(),
        "classifier_state": _unwrap(classifier).state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "config_snapshot": config,
        "safe_use_notice": _SAFE_USE_NOTICE,
    }

    # Atomic write: save to .tmp then rename
    final_path = output_dir / f"checkpoint_step_{step}.pt"
    tmp_path = output_dir / f"checkpoint_step_{step}.pt.tmp"
    torch.save(payload, str(tmp_path))
    tmp_path.replace(final_path)

    # Write SHA-256 hash
    file_hash = _sha256_file(final_path)
    hash_path = final_path.with_suffix(".sha256")
    hash_path.write_text(file_hash, encoding="utf-8")

    # Update latest symlink (or copy on Windows)
    latest_path = output_dir / "latest.pt"
    try:
        if latest_path.exists():
            latest_path.unlink()
        shutil.copy2(str(final_path), str(latest_path))
    except OSError as exc:
        logger.warning("Could not update latest.pt: %s", exc)

    if is_best:
        best_path = output_dir / "best.pt"
        try:
            shutil.copy2(str(final_path), str(best_path))
            best_hash_path = best_path.with_suffix(".sha256")
            best_hash_path.write_text(file_hash, encoding="utf-8")
            logger.info("Saved best checkpoint: %s", best_path)
        except OSError as exc:
            logger.warning("Could not write best.pt: %s", exc)

    logger.info(
        "Checkpoint saved: %s  (epoch=%d step=%d sha256=%s)",
        final_path.name,
        epoch,
        step,
        file_hash[:12] + "...",
    )
    return str(final_path)


def load_checkpoint_for_resume(
    checkpoint_path: str | Path,
    model: "torch.nn.Module",
    classifier: "torch.nn.Module",
    optimizer: "torch.optim.Optimizer",
    scaler: Optional[Any],
    device: "torch.device",
    verify_hash: bool = True,
) -> tuple[int, int]:
    """Load a checkpoint for training resumption.

    Args:
        checkpoint_path: Path to the .pt checkpoint file.
        model:           Backbone model (not DDP-wrapped at this point).
        classifier:      Classification head (not DDP-wrapped).
        optimizer:       Optimizer to restore state.
        scaler:          AMP GradScaler (may be None).
        device:          Target device.
        verify_hash:     If True, verify SHA-256 hash before loading.

    Returns:
        (start_epoch, start_step) tuple to resume from.

    Raises:
        FileNotFoundError: If checkpoint does not exist.
        RuntimeError:      If hash verification fails.
    """
    if not _TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required for checkpointing")

    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    if verify_hash:
        hash_path = ckpt_path.with_suffix(".sha256")
        if hash_path.exists():
            expected = hash_path.read_text(encoding="utf-8").strip()
            actual = _sha256_file(ckpt_path)
            if actual != expected:
                raise RuntimeError(
                    f"Checkpoint hash mismatch!\n"
                    f"  Expected: {expected}\n"
                    f"  Got:      {actual}\n"
                    f"  File:     {ckpt_path}\n"
                    "Checkpoint may be corrupted."
                )
            logger.info("Checkpoint hash verified: %s", actual[:12] + "...")
        else:
            logger.warning("No .sha256 file found for checkpoint — skipping hash verification")

    logger.info("Resuming from checkpoint: %s", ckpt_path)
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)

    # Load model weights (strip DDP prefix)
    model_state = ckpt.get("model_state", {})
    cleaned_model = {k.removeprefix("module."): v for k, v in model_state.items()}
    missing, unexpected = model.load_state_dict(cleaned_model, strict=True)
    if missing:
        logger.warning("Checkpoint missing model keys: %s", missing[:5])
    if unexpected:
        logger.warning("Checkpoint unexpected model keys: %s", unexpected[:5])

    # Load classifier weights
    clf_state = ckpt.get("classifier_state", {})
    if clf_state:
        cleaned_clf = {k.removeprefix("module."): v for k, v in clf_state.items()}
        classifier.load_state_dict(cleaned_clf, strict=True)

    # Load optimizer state
    if ckpt.get("optimizer_state"):
        try:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        except Exception as exc:
            logger.warning("Could not restore optimizer state: %s", exc)

    # Load scaler state
    if scaler is not None and ckpt.get("scaler_state"):
        try:
            scaler.load_state_dict(ckpt["scaler_state"])
        except Exception as exc:
            logger.warning("Could not restore scaler state: %s", exc)

    start_epoch = int(ckpt.get("epoch", 0))
    start_step = int(ckpt.get("global_step", 0))
    logger.info("Resumed from epoch=%d step=%d", start_epoch, start_step)
    return start_epoch, start_step
