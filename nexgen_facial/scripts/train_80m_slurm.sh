#!/usr/bin/env bash
#SBATCH --job-name=nexgen-face-80m
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/slurm-%j.out
set -euo pipefail
CONFIG="${CONFIG:-configs/large_scale_training_80m.yaml}"
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT="${MASTER_PORT:-29521}"
srun python -m torch.distributed.run \
  --nnodes="$SLURM_NNODES" \
  --nproc_per_node=8 \
  --rdzv_backend=c10d \
  --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
  -m training.large_scale_trainer_80m \
  --config "$CONFIG"
