# NexGen Facial Recognition Engine

Enterprise-grade, forensic-lab-ready facial recognition and verification platform for lawful, authorized, consent-based identity workflows.

## What this ZIP is

This is a production-oriented codebase scaffold plus an added 80M-image large-scale training pipeline. It includes API, security, compliance, evaluation, deployment, monitoring, and large-scale training modules.

It does **not** include trained weights. To produce a trained model, connect your authorized dataset, build governed manifests, run distributed training, and generate benchmark-specific reports.

## 80M-image training path

1. Prepare authorized dataset metadata with required columns:

```csv
image_path,identity_id,consent,lawful_basis,source_type
```

2. Build manifests:

```bash
bash scripts/build_manifest_80m.sh /secure/datasets/nexgen_faces /secure/datasets/metadata.csv
```

3. Train on one 8-GPU node:

```bash
NPROC_PER_NODE=8 bash scripts/train_resnet100_arcface_80m.sh configs/large_scale_training_80m.yaml
```

4. Train on SLURM:

```bash
sbatch scripts/train_80m_slurm.sh
```

5. Evaluate verification scores:

```bash
bash scripts/evaluate_80m.sh artifacts/reports/verification_scores.csv
```

## Important files

- `docs/80M_WORLD_CLASS_TRAINING_RUNBOOK.md`
- `docs/DATASET_GOVERNANCE_CHECKLIST.md`
- `configs/large_scale_training_80m.yaml`
- `data/manifest_builder_80m.py`
- `data/privacy_gate.py`
- `training/large_scale_trainer_80m.py`
- `models/iresnet_se.py`
- `losses/arcface_classifier.py`
- `evaluation/benchmark_protocol_80m.py`

## Safe use notice

This system is designed for lawful, authorized, consent-based, controlled identity verification and enrolled-gallery matching workflows. It is not designed for public mass surveillance, unauthorized tracking, scraping public faces, or unsupported biometric accuracy claims.
