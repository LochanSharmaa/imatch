# Dataset Governance Checklist

Use this before training any biometric model.

## Identity and consent

- Every image has an `identity_id`.
- Every image has active consent or another valid lawful basis.
- Consent revocation workflow exists.
- Dataset excludes public scraping and unauthorized social media collection.
- Every enrollment, deletion, and training inclusion decision is auditable.

## Metadata

Minimum required columns:

```csv
image_path,identity_id,consent,lawful_basis,source_type
```

Recommended additional columns:

```csv
quality_score,capture_device_type,lighting_bucket,pose_bucket,age_bucket,collection_date,retention_until
```

Do not infer protected attributes. Fairness reports should only use metadata that was lawfully provided and consented for evaluation.

## Quality and label noise

- Remove corrupt files.
- Remove exact duplicates with SHA-256.
- Remove near-duplicates with perceptual hash.
- Flag identities with unusually high image counts.
- Flag identities with only one image.
- Use human review for suspicious identity clusters.

## Privacy defaults

- Store raw images only where legally required.
- Store embeddings encrypted at rest.
- Restrict training data access by role.
- Log all access to biometric data.
- Support deletion workflow for templates and gallery entries.

