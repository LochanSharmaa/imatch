# NexGen 80M-Image Face Recognition Training Runbook

This repository is upgraded for large-scale training, but it does not contain trained weights. A trained model can only be produced on your infrastructure after you connect the authorized dataset, pass privacy gates, run distributed training, and evaluate benchmark-specific metrics.

## Non-negotiable use boundary

The system is for lawful, authorized, consent-based identity verification and enrolled-gallery matching only. Do not use it for public mass surveillance, unauthorized tracking, scraping public faces, or unsupported claims of universal accuracy.

## Required dataset layout

Recommended root:

```text
/secure/datasets/nexgen_faces/
  identity_000001/image_000001.jpg
  identity_000001/image_000002.jpg
  identity_000002/image_000001.jpg
```

Metadata CSV must contain at least:

```csv
image_path,identity_id,consent,lawful_basis,source_type,quality_score,capture_device_type,lighting_bucket
identity_000001/image_000001.jpg,identity_000001,true,explicit_consent,owned_collection,0.91,controlled_camera,normal
```

Accepted `lawful_basis` values:

- `explicit_consent`
- `contractual_identity_verification`
- `lawful_evidence_handling`
- `authorized_research_ethics_approved`

Rejected source types:

- `public_scrape`
- `unknown_web_crawl`
- `unauthorized_social_media`

## Step 1 — build governed manifests

```bash
cd nexgen_facial
bash scripts/build_manifest_80m.sh /secure/datasets/nexgen_faces /secure/datasets/metadata.csv
```

Outputs:

```text
manifests/train_80m.csv
manifests/val_80m.csv
manifests/test_80m.csv
manifests/rejected_rows.jsonl
manifests/manifest_stats.json
```

## Step 2 — edit training config

Open:

```text
configs/large_scale_training_80m.yaml
```

Set:

```yaml
paths:
  dataset_root: /secure/datasets/nexgen_faces
  manifest_train: manifests/train_80m.csv
  manifest_val: manifests/val_80m.csv
  manifest_test: manifests/test_80m.csv
```

## Step 3 — train baseline model

Single node, 8 GPUs:

```bash
NPROC_PER_NODE=8 bash scripts/train_resnet100_arcface_80m.sh configs/large_scale_training_80m.yaml
```

SLURM multi-node:

```bash
sbatch scripts/train_80m_slurm.sh
```

Main training module:

```text
training/large_scale_trainer_80m.py
```

Architecture:

```text
models/iresnet_se.py -> iresnet100_se
losses/arcface_classifier.py -> ArcMarginProduct
```

## Step 4 — create verification scores

After training, run the inference system over held-out pair manifests and write:

```text
artifacts/reports/verification_scores.csv
```

Required columns:

```csv
score,same_identity,quality,group
0.743,true,0.91,controlled_camera
0.221,false,0.88,controlled_camera
```

## Step 5 — benchmark-specific report

```bash
bash scripts/evaluate_80m.sh artifacts/reports/verification_scores.csv
```

This generates:

```text
artifacts/reports/verification_report.json
```

The report includes EER and TAR@FAR at configured FAR targets. Only these measured benchmark-specific numbers should be reported.

## Step 6 — production promotion gate

A checkpoint should not be deployed unless it has:

- verification report
- quality-bucket report
- bias/fairness report using only consented metadata
- model card
- checkpoint hash
- safe-use notice
- human-review threshold band

Promotion gate module:

```text
evaluation/model_promotion_gate.py
```

## What still must happen outside ChatGPT

- Real training on your GPU cluster
- Dataset deduplication and quality cleaning across all 80M images
- Label-noise audit
- Evaluation on your lawful benchmark protocol
- Manual review of false positives and false negatives
- Legal/privacy review for biometric processing
- Security review before production deployment

