"""Distributed training helpers for NexGen Facial Engine.

Wraps torch.distributed initialization, rank helpers, and cleanup.
Provides a main-process-only decorator to guard log/file writes.
"""
from __future__ import annotations

import functools
import logging
import os
from typing import Any, Callable, TypeVar

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

try:
    import torch
    import torch.distributed as dist
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False
    dist = None  # type: ignore[assignment]


def init_distributed_process_group(backend: str = "nccl") -> tuple[int, int, int]:
    """Initialize the torch.distributed process group.

    Reads RANK, WORLD_SIZE, LOCAL_RANK from environment (set by torchrun).
    Falls back to single-process mode if WORLD_SIZE is not set.

    Args:
        backend: "nccl" for GPU training, "gloo" for CPU/Windows.

    Returns:
        (rank, world_size, local_rank) tuple.

    Raises:
        RuntimeError: If PyTorch is not available.
    """
    if not _TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required for distributed training")

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1:
        if not torch.cuda.is_available() and backend == "nccl":
            logger.warning(
                "NCCL backend requested but CUDA not available. "
                "Falling back to 'gloo' backend."
            )
            backend = "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)

        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
            logger.info(
                "Distributed process group initialized: backend=%s rank=%d/%d local_rank=%d",
                backend,
                rank,
                world_size,
                local_rank,
            )
    else:
        logger.info("Single-process mode (no distributed training)")

    return rank, world_size, local_rank


def cleanup_distributed() -> None:
    """Destroy the distributed process group if initialized."""
    if (
        _TORCH_AVAILABLE
        and dist is not None
        and dist.is_available()
        and dist.is_initialized()
    ):
        dist.destroy_process_group()
        logger.info("Distributed process group destroyed")


def get_rank() -> int:
    """Return the global rank of this process (0 in single-process mode)."""
    if _TORCH_AVAILABLE and dist is not None and dist.is_initialized():
        return dist.get_rank()
    return 0


def get_world_size() -> int:
    """Return the total number of processes (1 in single-process mode)."""
    if _TORCH_AVAILABLE and dist is not None and dist.is_initialized():
        return dist.get_world_size()
    return 1


def get_local_rank() -> int:
    """Return the local rank on this node from environment."""
    return int(os.environ.get("LOCAL_RANK", "0"))


def is_main_process() -> bool:
    """Return True only for rank 0 (the main process)."""
    return get_rank() == 0


def barrier() -> None:
    """Synchronize all processes (no-op in single-process mode)."""
    if _TORCH_AVAILABLE and dist is not None and dist.is_initialized():
        dist.barrier()


def main_process_only(func: F) -> F:
    """Decorator: execute the function only on rank 0, return None on others.

    Usage:
        @main_process_only
        def log_to_disk(path, data):
            ...
    """
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if is_main_process():
            return func(*args, **kwargs)
        return None
    return wrapper  # type: ignore[return-value]


def all_reduce_mean(tensor: "torch.Tensor") -> "torch.Tensor":
    """Average a tensor across all processes.

    Args:
        tensor: Scalar or tensor to reduce.

    Returns:
        Mean-reduced tensor.
    """
    if not _TORCH_AVAILABLE:
        return tensor
    if dist is not None and dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor = tensor / get_world_size()
    return tensor
