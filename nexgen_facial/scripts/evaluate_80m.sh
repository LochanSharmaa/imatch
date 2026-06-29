#!/usr/bin/env bash
set -euo pipefail
SCORES="${1:?Usage: evaluate_80m.sh artifacts/reports/verification_scores.csv}"
python -m evaluation.benchmark_protocol_80m \
  --scores "$SCORES" \
  --out artifacts/reports/verification_report.json \
  --far 0.001 0.0001 0.00001 0.000001
