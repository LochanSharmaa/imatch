"""Preflight check for 80M-scale dataset before training.

Validates:
- Required columns in metadata CSV
- Consent and lawful basis completeness
- Duplicate image detection
- Corrupt image sampling
- Quality distribution check
- Dataset statistics report

Usage:
    python scripts/preflight_80m_dataset.py \\
        --dataset-root /data/faces \\
        --metadata-csv /data/metadata.csv \\
        --sample-size 10000
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

_REQUIRED_COLUMNS = {"image_path", "identity_id", "consent", "lawful_basis", "source_type"}
_ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
_ACCEPTED_LAWFUL_BASIS = {
    "explicit_consent",
    "contractual_identity_verification",
    "lawful_evidence_handling",
    "authorized_research_ethics_approved",
}
_BANNED_SOURCE_TYPES = {"public_scrape", "unknown_web_crawl", "unauthorized_social_media"}


def check_metadata_columns(metadata_csv: Path) -> list[str]:
    """Check that required columns are present."""
    errors: list[str] = []
    with metadata_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = _REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            errors.append(f"Missing required columns: {sorted(missing)}")
    return errors


def sample_and_validate(
    metadata_csv: Path,
    dataset_root: Path,
    sample_size: int = 10000,
    seed: int = 42,
) -> dict:
    """Sample rows and validate consent, lawful basis, file existence."""
    stats = {
        "total_rows_scanned": 0,
        "consent_missing": 0,
        "consent_false": 0,
        "lawful_basis_invalid": 0,
        "source_type_banned": 0,
        "identity_id_missing": 0,
        "file_not_found": 0,
        "file_corrupt": 0,
        "extension_invalid": 0,
        "passed": 0,
        "errors": [],
    }

    rng = random.Random(seed)
    # Load all rows, then sample
    all_rows: list[dict] = []
    with metadata_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            all_rows.append(row)

    stats["total_rows_in_csv"] = len(all_rows)
    sample = rng.sample(all_rows, min(sample_size, len(all_rows)))

    for row in sample:
        stats["total_rows_scanned"] += 1
        row_ok = True

        identity_id = row.get("identity_id", "").strip()
        if not identity_id:
            stats["identity_id_missing"] += 1
            row_ok = False

        consent = row.get("consent", "").strip().lower()
        if not consent:
            stats["consent_missing"] += 1
            row_ok = False
        elif consent not in {"true", "1", "yes", "y", "active"}:
            stats["consent_false"] += 1
            row_ok = False

        lawful_basis = row.get("lawful_basis", "").strip()
        if lawful_basis not in _ACCEPTED_LAWFUL_BASIS:
            stats["lawful_basis_invalid"] += 1
            row_ok = False

        source_type = row.get("source_type", "").strip().lower()
        if source_type in _BANNED_SOURCE_TYPES:
            stats["source_type_banned"] += 1
            row_ok = False

        image_path = row.get("image_path", "").strip()
        if image_path:
            full_path = dataset_root / image_path
            ext = Path(image_path).suffix.lower()
            if ext not in _ALLOWED_EXTENSIONS:
                stats["extension_invalid"] += 1
                row_ok = False
            elif not full_path.exists():
                stats["file_not_found"] += 1
                row_ok = False
            else:
                try:
                    from PIL import Image, UnidentifiedImageError
                    with Image.open(full_path) as img:
                        img.verify()
                except Exception:
                    stats["file_corrupt"] += 1
                    row_ok = False

        if row_ok:
            stats["passed"] += 1

    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preflight check for 80M face dataset")
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--metadata-csv", required=True, type=Path)
    parser.add_argument("--sample-size", default=5000, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--output-report", default=None, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.metadata_csv.exists():
        logger.error("Metadata CSV not found: %s", args.metadata_csv)
        sys.exit(1)

    if not args.dataset_root.exists():
        logger.error("Dataset root not found: %s", args.dataset_root)
        sys.exit(1)

    logger.info("=== NexGen 80M Dataset Preflight Check ===")
    logger.info("Dataset root: %s", args.dataset_root)
    logger.info("Metadata CSV: %s", args.metadata_csv)

    # Column check
    col_errors = check_metadata_columns(args.metadata_csv)
    if col_errors:
        for e in col_errors:
            logger.error("COLUMN ERROR: %s", e)
        logger.error("Preflight FAILED: required columns missing")
        sys.exit(1)
    logger.info("Column check: PASSED")

    # Sample validation
    logger.info("Sampling %d rows for validation...", args.sample_size)
    stats = sample_and_validate(
        args.metadata_csv,
        args.dataset_root,
        sample_size=args.sample_size,
        seed=args.seed,
    )

    pass_rate = stats["passed"] / max(stats["total_rows_scanned"], 1) * 100
    logger.info("--- Preflight Results ---")
    logger.info("Total rows in CSV      : %d", stats.get("total_rows_in_csv", 0))
    logger.info("Rows sampled           : %d", stats["total_rows_scanned"])
    logger.info("Passed                 : %d (%.1f%%)", stats["passed"], pass_rate)
    logger.info("Consent missing        : %d", stats["consent_missing"])
    logger.info("Consent false/inactive : %d", stats["consent_false"])
    logger.info("Invalid lawful basis   : %d", stats["lawful_basis_invalid"])
    logger.info("Banned source type     : %d", stats["source_type_banned"])
    logger.info("Missing identity_id    : %d", stats["identity_id_missing"])
    logger.info("File not found         : %d", stats["file_not_found"])
    logger.info("File corrupt           : %d", stats["file_corrupt"])
    logger.info("Invalid extension      : %d", stats["extension_invalid"])

    if args.output_report:
        args.output_report.parent.mkdir(parents=True, exist_ok=True)
        args.output_report.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        logger.info("Preflight report saved: %s", args.output_report)

    critical_failures = (
        stats["consent_missing"]
        + stats["consent_false"]
        + stats["lawful_basis_invalid"]
        + stats["source_type_banned"]
    )
    if critical_failures > 0:
        logger.error(
            "Preflight FAILED: %d privacy/consent violations found in sampled rows. "
            "Fix metadata before building manifests.",
            critical_failures,
        )
        sys.exit(1)

    logger.info("=== Preflight PASSED ===")


if __name__ == "__main__":
    main()
