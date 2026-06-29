"""Optimizer builders for NexGen Facial Engine training.

Supports AdamW and SGD with:
- Layer-wise learning rate decay (LLRD)
- Weight decay exclusion for normalization and bias layers
"""
from __future__ import annotations

import logging
import re
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


def _no_weight_decay_names(model: "nn.Module") -> set[str]:
    """Return parameter names that should NOT receive weight decay.

    Convention: skip BatchNorm, LayerNorm, bias, and PReLU weight parameters.
    """
    no_decay: set[str] = set()
    for name, module in model.named_modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
            for param_name, _ in module.named_parameters(recurse=False):
                no_decay.add(f"{name}.{param_name}" if name else param_name)
    for name, param in model.named_parameters():
        if name.endswith(".bias"):
            no_decay.add(name)
        if "prelu" in name.lower():
            no_decay.add(name)
    return no_decay


def build_param_groups(
    model: "nn.Module",
    base_lr: float,
    weight_decay: float,
    layer_decay: float = 1.0,
) -> list[dict[str, Any]]:
    """Build parameter groups with weight decay exclusion and optional LLRD.

    Args:
        model:        The model whose parameters to group.
        base_lr:      Base learning rate.
        weight_decay: L2 weight decay coefficient.
        layer_decay:  Layer-wise LR decay factor. 1.0 = no LLRD.

    Returns:
        List of parameter group dicts for the optimizer.
    """
    no_decay_names = _no_weight_decay_names(model)
    all_params = list(model.named_parameters())

    if layer_decay < 1.0:
        # Collect layer depth for LLRD
        layer_names = []
        for name, _ in all_params:
            # Extract stage number heuristically from name
            match = re.search(r"stage(\d+)", name)
            depth = int(match.group(1)) if match else 0
            layer_names.append(depth)
        max_depth = max(layer_names) if layer_names else 1
    else:
        layer_names = [0] * len(all_params)
        max_depth = 1

    groups: list[dict[str, Any]] = []
    for (name, param), depth in zip(all_params, layer_names):
        if not param.requires_grad:
            continue
        lr = base_lr * (layer_decay ** (max_depth - depth))
        wd = 0.0 if name in no_decay_names else weight_decay
        groups.append(
            {
                "params": [param],
                "lr": lr,
                "weight_decay": wd,
                "name": name,
            }
        )
    logger.debug(
        "Built %d param groups (no_decay=%d)", len(groups), len(no_decay_names)
    )
    return groups


def build_optimizer(
    model: "nn.Module",
    optimizer_name: str,
    learning_rate: float,
    weight_decay: float,
    layer_decay: float = 1.0,
    momentum: float = 0.9,
    additional_modules: Optional[list["nn.Module"]] = None,
) -> "torch.optim.Optimizer":
    """Build an optimizer for the model.

    Args:
        model:             Main backbone model.
        optimizer_name:    "adamw" or "sgd".
        learning_rate:     Base learning rate.
        weight_decay:      L2 regularization coefficient.
        layer_decay:       Layer-wise LR decay (1.0 = disabled).
        momentum:          Momentum for SGD.
        additional_modules: Extra modules (e.g. classifier head) to include.

    Returns:
        Configured optimizer.

    Raises:
        ValueError: If optimizer_name is not supported.
    """
    if not _TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required")

    # Build combined parameter list
    all_models: list["nn.Module"] = [model]
    if additional_modules:
        all_models.extend(additional_modules)

    # Merge param groups from all modules
    param_groups: list[dict[str, Any]] = []
    for mod in all_models:
        param_groups.extend(
            build_param_groups(mod, learning_rate, weight_decay, layer_decay)
        )

    name = optimizer_name.lower()
    if name == "adamw":
        optimizer = torch.optim.AdamW(param_groups, lr=learning_rate, weight_decay=weight_decay)
    elif name == "sgd":
        optimizer = torch.optim.SGD(
            param_groups, lr=learning_rate, momentum=momentum, nesterov=True
        )
    else:
        raise ValueError(
            f"Unsupported optimizer: '{optimizer_name}'. Choose 'adamw' or 'sgd'."
        )
    logger.info(
        "Built %s optimizer: lr=%.2e wd=%.2e groups=%d",
        optimizer_name,
        learning_rate,
        weight_decay,
        len(param_groups),
    )
    return optimizer
