"""Distributed 80M-scale face recognition training entrypoint.

SAFETY: Refuses to train unless the manifest contains consent and lawful_basis columns
and all sampled rows pass the privacy gate. Emits audit events for training lifecycle.

Usage (single GPU):
    python -m training.large_scale_trainer_80m --config configs/large_scale_training_80m.yaml

Usage (multi-GPU with torchrun):
    torchrun --nproc_per_node=8 -m training.large_scale_trainer_80m \\
        --config configs/large_scale_training_80m.yaml

Usage (resume):
    python -m training.large_scale_trainer_80m \\
        --config configs/large_scale_training_80m.yaml \\
        --resume outputs/80m_training/checkpoints/latest.pt
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Optional

import yaml

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.cuda.amp import GradScaler, autocast
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader, DistributedSampler
    from torchvision import transforms
    _TORCH_AVAILABLE = True
except Exception:
    _TORCH_AVAILABLE = False
    logger.error("PyTorch or torchvision not installed. Training cannot proceed.")

try:
    from torch.utils.tensorboard import SummaryWriter
    _TB_AVAILABLE = True
except ImportError:
    _TB_AVAILABLE = False

from data.privacy_gate import DatasetPrivacyGate, PrivacyGateConfig
from data.sharded_dataset import ManifestFaceDataset
from losses.arcface_classifier import ArcMarginProduct
from models.iresnet_se import iresnet100_se
from training.checkpointing import save_checkpoint, load_checkpoint_for_resume
from training.distributed import (
    init_distributed_process_group,
    cleanup_distributed,
    is_main_process,
    barrier,
    all_reduce_mean,
    get_local_rank,
    get_rank,
    get_world_size,
)
from training.optimizer import build_optimizer
from training.scheduler import scheduler_factory


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    return data


# ---------------------------------------------------------------------------
# Privacy gate
# ---------------------------------------------------------------------------

def assert_manifest_privacy(manifest_path: Path, max_rows_to_scan: int = 200_000) -> None:
    """Verify privacy columns exist and sampled rows pass the privacy gate.

    Raises:
        ValueError: If columns are missing or any sampled row is rejected.
    """
    gate = DatasetPrivacyGate(PrivacyGateConfig())
    required = {"image_path", "identity_id", "consent", "lawful_basis", "source_type"}
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Manifest '{manifest_path}' is missing required privacy columns: "
                f"{sorted(missing)}. Training halted."
            )
        checked = 0
        for row in reader:
            decision = gate.validate_row(row)
            if not decision.accepted:
                raise ValueError(
                    f"Privacy gate rejected a row in '{manifest_path}': "
                    f"{decision.reasons}. Training halted."
                )
            checked += 1
            if checked >= max_rows_to_scan:
                break
    if checked == 0:
        raise ValueError(f"Manifest '{manifest_path}' is empty. Training halted.")
    logger.info("Privacy gate passed: checked %d rows in %s", checked, manifest_path)


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------

def build_transforms(image_size: int) -> "transforms.Compose":
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            transforms.RandomErasing(p=0.08, scale=(0.02, 0.12), ratio=(0.3, 3.3), value=0.0),
        ]
    )


# ---------------------------------------------------------------------------
# Audit helpers
# ---------------------------------------------------------------------------

def write_audit_event(audit_path: Path, event: dict[str, Any]) -> None:
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"timestamp_unix": time.time(), **event}
    with audit_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, sort_keys=True) + "\n")


def write_train_metric(metrics_path: Path, record: dict[str, Any]) -> None:
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(
    config_path: str | Path,
    resume_checkpoint: Optional[str | Path] = None,
    train_manifest_override: Optional[str | Path] = None,
    val_manifest_override: Optional[str | Path] = None,
    output_dir_override: Optional[str | Path] = None,
) -> None:
    if not _TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required for training")

    config = load_yaml(config_path)
    rank, world_size, local_rank = init_distributed_process_group(
        backend="nccl" if torch.cuda.is_available() else "gloo"
    )
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    # Paths
    paths_cfg = config.get("paths", {})
    train_manifest = Path(train_manifest_override or paths_cfg.get("manifest_train", "manifests/train_80m.csv"))
    val_manifest_path = Path(val_manifest_override or paths_cfg.get("manifest_val", "manifests/val_80m.csv"))
    output_dir = Path(output_dir_override or paths_cfg.get("output_dir", "outputs/80m_training"))
    audit_log = output_dir / "logs" / "training_audit.jsonl"
    metrics_log = output_dir / "logs" / "train_metrics.jsonl"
    ckpt_dir = output_dir / "checkpoints"
    dataset_root = Path(paths_cfg.get("dataset_root", "."))

    # Training config
    training_cfg = config.get("training", {})
    model_cfg = config.get("model", {})
    clf_cfg = config.get("classification_head", {})

    seed = int(training_cfg.get("seed", 20260629))
    epochs = int(training_cfg.get("epochs", 24))
    batch_size = int(training_cfg.get("per_gpu_batch_size", 256))
    num_workers = int(training_cfg.get("num_workers_per_gpu", 8))
    pin_memory = bool(training_cfg.get("pin_memory", True))
    persistent_workers = bool(training_cfg.get("persistent_workers", True))
    prefetch_factor = int(training_cfg.get("prefetch_factor", 4))
    grad_accum = int(training_cfg.get("gradient_accumulation_steps", 1))
    grad_clip = float(training_cfg.get("gradient_clip_norm", 5.0))
    checkpoint_interval = int(training_cfg.get("checkpoint_interval_steps", 5000))
    val_interval = int(training_cfg.get("validate_interval_steps", 10000))
    log_interval = int(training_cfg.get("log_interval_steps", 100))
    use_amp = bool(model_cfg.get("fp16", True)) and torch.cuda.is_available()
    channels_last = bool(model_cfg.get("channels_last", True))
    image_size = int(model_cfg.get("image_size", 112))
    embedding_dim = int(model_cfg.get("embedding_dim", 512))
    dropout = float(model_cfg.get("dropout", 0.4))

    torch.manual_seed(seed + rank)

    # Privacy gate — refuse to train on unauthorized data
    assert_manifest_privacy(train_manifest)

    if is_main_process():
        output_dir.mkdir(parents=True, exist_ok=True)
        write_audit_event(
            audit_log,
            {
                "action": "training_started",
                "config_path": str(config_path),
                "world_size": world_size,
                "train_manifest": str(train_manifest),
            },
        )
        logger.info("Training with manifest: %s", train_manifest)

    # Dataset
    dataset = ManifestFaceDataset(
        train_manifest,
        dataset_root,
        transform=build_transforms(image_size),
    )
    num_classes = len(dataset.label_encoder)
    logger.info("Dataset: %d images, %d identities", len(dataset), num_classes)

    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=seed
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        persistent_workers=persistent_workers and num_workers > 0,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        drop_last=True,
    )

    # Model
    model = iresnet100_se(embedding_dim=embedding_dim, dropout=dropout).to(device)
    if channels_last and torch.cuda.is_available():
        model = model.to(memory_format=torch.channels_last)

    classifier = ArcMarginProduct(
        embedding_dim=embedding_dim,
        num_classes=num_classes,
        scale=float(clf_cfg.get("scale", 64.0)),
        margin=float(clf_cfg.get("margin", 0.5)),
        easy_margin=bool(clf_cfg.get("easy_margin", False)),
    ).to(device)

    # Optimizer & Scheduler
    optimizer = build_optimizer(
        model,
        optimizer_name=str(training_cfg.get("optimizer", "adamw")),
        learning_rate=float(training_cfg.get("learning_rate", 0.001)),
        weight_decay=float(training_cfg.get("weight_decay", 0.05)),
        additional_modules=[classifier],
    )

    scaler = GradScaler(enabled=use_amp)

    steps_per_epoch = len(loader)
    scheduler = scheduler_factory(optimizer, config, steps_per_epoch)

    # Resume
    start_epoch = 0
    global_step = 0
    best_val_tar = 0.0

    if resume_checkpoint:
        ckpt_path = Path(resume_checkpoint)
        if ckpt_path.exists():
            start_epoch, global_step = load_checkpoint_for_resume(
                ckpt_path, model, classifier, optimizer, scaler, device
            )
            logger.info("Resumed from step=%d epoch=%d", global_step, start_epoch)
        else:
            logger.warning("Resume checkpoint not found: %s — starting from scratch", ckpt_path)

    # DDP
    if world_size > 1:
        model = DDP(
            model,
            device_ids=[local_rank] if torch.cuda.is_available() else None,
            find_unused_parameters=False,
        )
        classifier = DDP(
            classifier,
            device_ids=[local_rank] if torch.cuda.is_available() else None,
            find_unused_parameters=False,
        )

    # TensorBoard
    writer = None
    if is_main_process() and _TB_AVAILABLE:
        tb_dir = output_dir / "tensorboard"
        tb_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(str(tb_dir))
        logger.info("TensorBoard logging to %s", tb_dir)

    # Training loop
    model.train()
    classifier.train()
    examples_seen = 0
    t_step_start = time.time()

    for epoch in range(start_epoch, epochs):
        sampler.set_epoch(epoch)

        for batch_idx, batch in enumerate(loader):
            images, targets, quality_scores = batch
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True).long()
            if channels_last and torch.cuda.is_available():
                images = images.to(memory_format=torch.channels_last)

            # Forward + loss
            with autocast(enabled=use_amp):
                embeddings = model(images)
                logits = classifier(embeddings, targets)
                loss = F.cross_entropy(logits, targets)
                if grad_accum > 1:
                    loss = loss / grad_accum

            scaler.scale(loss).backward()

            if (batch_idx + 1) % grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()) + list(classifier.parameters()),
                    grad_clip,
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if not isinstance(scheduler, type(None)):
                    try:
                        scheduler.step()
                    except Exception:
                        pass

            global_step += 1
            examples_seen += images.size(0) * world_size

            # Logging
            if is_main_process() and global_step % log_interval == 0:
                elapsed = time.time() - t_step_start
                examples_per_sec = (images.size(0) * world_size * log_interval) / max(elapsed, 1e-6)
                current_lr = optimizer.param_groups[0]["lr"]
                loss_val = float(loss.detach().cpu()) * grad_accum

                gpu_mem_gb = 0.0
                if torch.cuda.is_available():
                    gpu_mem_gb = torch.cuda.max_memory_allocated(device) / 1e9

                metric_record = {
                    "epoch": epoch,
                    "step": global_step,
                    "loss": round(loss_val, 6),
                    "lr": round(current_lr, 8),
                    "examples_per_sec": round(examples_per_sec, 1),
                    "gpu_memory_gb": round(gpu_mem_gb, 2),
                    "examples_seen": examples_seen,
                }
                write_train_metric(metrics_log, metric_record)
                write_audit_event(
                    audit_log,
                    {"action": "train_step", **metric_record},
                )

                if writer is not None:
                    writer.add_scalar("train/loss", loss_val, global_step)
                    writer.add_scalar("train/lr", current_lr, global_step)
                    writer.add_scalar("train/examples_per_sec", examples_per_sec, global_step)
                    writer.add_scalar("train/gpu_memory_gb", gpu_mem_gb, global_step)

                logger.info(
                    "E%02d S%07d  loss=%.4f  lr=%.2e  %.0f ex/s  GPU=%.1fGB",
                    epoch,
                    global_step,
                    loss_val,
                    current_lr,
                    examples_per_sec,
                    gpu_mem_gb,
                )
                t_step_start = time.time()

            # Checkpoint
            if global_step % checkpoint_interval == 0:
                barrier()
                save_checkpoint(
                    ckpt_dir, global_step, epoch,
                    model, classifier, optimizer, scaler, config, rank
                )

    # Final checkpoint
    barrier()
    save_checkpoint(
        ckpt_dir, global_step, epochs,
        model, classifier, optimizer, scaler, config, rank, is_best=True
    )

    if is_main_process():
        write_audit_event(
            audit_log,
            {
                "action": "training_completed",
                "final_step": global_step,
                "epochs_completed": epochs,
                "examples_seen": examples_seen,
            },
        )
        logger.info("Training complete. Final step: %d", global_step)

    if writer is not None:
        writer.close()
    cleanup_distributed()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train NexGen face recognition model at 80M scale"
    )
    parser.add_argument(
        "--config",
        default="configs/large_scale_training_80m.yaml",
        help="Path to YAML training config",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Path to checkpoint to resume from",
    )
    parser.add_argument(
        "--local-rank",
        type=int,
        default=None,
        help="Local rank (set automatically by torchrun)",
    )
    parser.add_argument(
        "--train-manifest",
        default=None,
        help="Override train manifest path from config",
    )
    parser.add_argument(
        "--val-manifest",
        default=None,
        help="Override val manifest path from config",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override output directory from config",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()
    # torchrun sets LOCAL_RANK env var; also handle legacy --local-rank
    if args.local_rank is not None and "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = str(args.local_rank)
    train(
        config_path=args.config,
        resume_checkpoint=args.resume,
        train_manifest_override=args.train_manifest,
        val_manifest_override=args.val_manifest,
        output_dir_override=args.output_dir,
    )


if __name__ == "__main__":
    main()
