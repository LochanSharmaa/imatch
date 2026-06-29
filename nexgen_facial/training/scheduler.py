"""Learning rate schedulers for NexGen Facial Engine training.

Provides:
- WarmupCosineScheduler: linear warmup then cosine annealing
- StepScheduler: multiply LR by gamma every N steps
- PlateauScheduler: reduce on validation plateau
- scheduler_factory: build from config dict
"""
from __future__ import annotations

import logging
import math
from typing import Any, Optional

logger = logging.getLogger(__name__)

try:
    import torch
    from torch.optim import Optimizer
    from torch.optim.lr_scheduler import _LRScheduler, ReduceLROnPlateau
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False
    logger.warning("PyTorch not available — schedulers cannot be instantiated")
    _LRScheduler = object
    Optimizer = object


class WarmupCosineScheduler(_LRScheduler):
    """Linear warmup followed by cosine annealing.

    Args:
        optimizer:       PyTorch optimizer.
        warmup_steps:    Number of linear warmup steps.
        total_steps:     Total training steps.
        min_lr_ratio:    Minimum LR as a fraction of base_lr (default 1e-2).
        last_epoch:      Step to resume from (default -1 = start from scratch).
    """

    def __init__(
        self,
        optimizer: "Optimizer",
        warmup_steps: int,
        total_steps: int,
        min_lr_ratio: float = 0.01,
        last_epoch: int = -1,
    ) -> None:
        if not _TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required")
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}")
        if total_steps <= 0:
            raise ValueError(f"total_steps must be positive, got {total_steps}")
        self.warmup_steps = int(warmup_steps)
        self.total_steps = int(total_steps)
        self.min_lr_ratio = float(min_lr_ratio)
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> list[float]:
        step = self.last_epoch
        if step < self.warmup_steps:
            # Linear warmup
            scale = float(step + 1) / float(max(1, self.warmup_steps))
            return [base_lr * scale for base_lr in self.base_lrs]
        # Cosine decay
        progress = (step - self.warmup_steps) / float(
            max(1, self.total_steps - self.warmup_steps)
        )
        progress = min(1.0, progress)
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [
            self.min_lr_ratio * base_lr
            + (1.0 - self.min_lr_ratio) * base_lr * cosine_factor
            for base_lr in self.base_lrs
        ]


class StepScheduler(_LRScheduler):
    """Multiply LR by gamma every `step_size` steps.

    Args:
        optimizer:  PyTorch optimizer.
        step_size:  Number of steps between LR reductions.
        gamma:      Multiplicative factor (e.g. 0.1).
        last_epoch: Resume step.
    """

    def __init__(
        self,
        optimizer: "Optimizer",
        step_size: int,
        gamma: float = 0.1,
        last_epoch: int = -1,
    ) -> None:
        if not _TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required")
        self.step_size = int(step_size)
        self.gamma = float(gamma)
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> list[float]:
        factor = self.gamma ** (self.last_epoch // self.step_size)
        return [base_lr * factor for base_lr in self.base_lrs]


def scheduler_factory(
    optimizer: "Optimizer",
    config: dict[str, Any],
    steps_per_epoch: int,
) -> Any:
    """Build a scheduler from a training config dict.

    Args:
        optimizer:        The optimizer to schedule.
        config:           Full training config dict. Reads from config['training'].
        steps_per_epoch:  Number of steps per epoch (len(dataloader)).

    Returns:
        A scheduler instance. For 'plateau', returns ReduceLROnPlateau which
        must be stepped with a metric value.

    Raises:
        ValueError: If scheduler name is not supported.
    """
    if not _TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required")

    training_cfg = config.get("training", config)
    scheduler_name = str(training_cfg.get("scheduler", "cosine")).lower()
    epochs = int(training_cfg.get("epochs", 24))
    warmup_epochs = int(training_cfg.get("warmup_epochs", 1))
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = epochs * steps_per_epoch

    if scheduler_name == "cosine":
        sch = WarmupCosineScheduler(
            optimizer=optimizer,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            min_lr_ratio=float(training_cfg.get("min_lr_ratio", 0.01)),
        )
        logger.info(
            "WarmupCosineScheduler: warmup=%d steps total=%d steps", warmup_steps, total_steps
        )
        return sch
    if scheduler_name == "step":
        decay_epochs = int(training_cfg.get("decay_epochs", 8))
        gamma = float(training_cfg.get("scheduler_gamma", 0.1))
        sch = StepScheduler(optimizer, step_size=decay_epochs * steps_per_epoch, gamma=gamma)
        logger.info("StepScheduler: step_size=%d gamma=%.2f", decay_epochs * steps_per_epoch, gamma)
        return sch
    if scheduler_name == "plateau":
        sch = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(training_cfg.get("plateau_factor", 0.5)),
            patience=int(training_cfg.get("plateau_patience", 3)),
            min_lr=float(training_cfg.get("min_learning_rate", 1e-6)),
        )
        logger.info("ReduceLROnPlateau scheduler")
        return sch
    raise ValueError(
        f"Unsupported scheduler: '{scheduler_name}'. Choose 'cosine', 'step', or 'plateau'."
    )
