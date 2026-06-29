#!/usr/bin/env bash
set -euo pipefail
DATASET_ROOT="${1:?Usage: build_manifest_80m.sh /secure/dataset/root /secure/metadata.csv}"
METADATA_CSV="${2:?Usage: build_manifest_80m.sh /secure/dataset/root /secure/metadata.csv}"
python -m data.manifest_builder_80m \
  --dataset-root "$DATASET_ROOT" \
  --metadata-csv "$METADATA_CSV" \
  --output-dir manifests \
  --min-images-per-identity 2 \
  --max-images-per-identity 5000
python scripts/preflight_80m_dataset.py --manifest manifests/train_80m.csv --max-rows 500000
