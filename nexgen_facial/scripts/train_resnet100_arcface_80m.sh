#!/usr/bin/env bash
set -euo pipefail
CONFIG="${1:-configs/large_scale_training_80m.yaml}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_PORT="${MASTER_PORT:-29521}"
python -m torch.distributed.run \
  --nproc_per_node="$NPROC_PER_NODE" \
  --master_port="$MASTER_PORT" \
  -m training.large_scale_trainer_80m \
  --config "$CONFIG"
