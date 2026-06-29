"""Dataset privacy and lawful-use validation gate for biometric training manifests."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence
import csv
import json
import time


@dataclass(frozen=True)
class PrivacyGateConfig:
    """Rules that must pass before a row can enter biometric model training."""

    require_consent: bool = True
    consent_column: str = "consent"
    identity_column: str = "identity_id"
    lawful_basis_column: str = "lawful_basis"
    source_column: str = "source_type"
    image_path_column: str = "image_path"
    accepted_lawful_basis: tuple[str, ...] = (
        "explicit_consent",
        "contractual_identity_verification",
        "lawful_evidence_handling",
        "authorized_research_ethics_approved",
    )
    banned_source_types: tuple[str, ...] = (
        "public_scrape",
        "unknown_web_crawl",
        "unauthorized_social_media",
    )


@dataclass(frozen=True)
class GateDecision:
    """Result of validating one manifest row."""

    accepted: bool
    reasons: tuple[str, ...]


class DatasetPrivacyGate:
    """Rejects rows that do not satisfy consent, identity, and lawful-use rules."""

    def __init__(self, config: PrivacyGateConfig | None = None) -> None:
        self.config = config or PrivacyGateConfig()

    def validate_row(self, row: Mapping[str, object]) -> GateDecision:
        reasons: list[str] = []
        cfg = self.config

        image_path = str(row.get(cfg.image_path_column, "")).strip()
        identity_id = str(row.get(cfg.identity_column, "")).strip()
        lawful_basis = str(row.get(cfg.lawful_basis_column, "")).strip()
        source_type = str(row.get(cfg.source_column, "")).strip().lower()
        consent_value = str(row.get(cfg.consent_column, "")).strip().lower()

        if not image_path:
            reasons.append("missing_image_path")
        if not identity_id:
            reasons.append("missing_identity_id")
        if cfg.require_consent and consent_value not in {"true", "1", "yes", "y", "active"}:
            reasons.append("missing_or_inactive_consent")
        if lawful_basis not in cfg.accepted_lawful_basis:
            reasons.append("invalid_lawful_basis")
        if source_type in cfg.banned_source_types:
            reasons.append("banned_source_type")

        return GateDecision(accepted=not reasons, reasons=tuple(reasons))

    def filter_csv(self, input_csv: str | Path, accepted_csv: str | Path, rejected_jsonl: str | Path) -> dict[str, int]:
        """Filter a manifest CSV and write accepted rows plus rejected audit records."""
        input_path = Path(input_csv)
        accepted_path = Path(accepted_csv)
        rejected_path = Path(rejected_jsonl)
        accepted_path.parent.mkdir(parents=True, exist_ok=True)
        rejected_path.parent.mkdir(parents=True, exist_ok=True)

        accepted = 0
        rejected = 0
        with input_path.open("r", encoding="utf-8", newline="") as src:
            reader = csv.DictReader(src)
            if not reader.fieldnames:
                raise ValueError(f"Manifest has no header: {input_path}")
            with accepted_path.open("w", encoding="utf-8", newline="") as dst, rejected_path.open("w", encoding="utf-8") as rej:
                writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
                writer.writeheader()
                for row_idx, row in enumerate(reader, start=2):
                    decision = self.validate_row(row)
                    if decision.accepted:
                        writer.writerow(row)
                        accepted += 1
                    else:
                        payload = {
                            "timestamp_unix": time.time(),
                            "row_number": row_idx,
                            "identity_id": row.get(self.config.identity_column, ""),
                            "image_path": row.get(self.config.image_path_column, ""),
                            "reasons": decision.reasons,
                        }
                        rej.write(json.dumps(payload, sort_keys=True) + "\n")
                        rejected += 1
        return {"accepted": accepted, "rejected": rejected}


def require_manifest_columns(fieldnames: Sequence[str], required: Iterable[str]) -> None:
    """Raise ValueError when a manifest is missing required columns."""
    missing = sorted(set(required) - set(fieldnames))
    if missing:
        raise ValueError(f"Manifest missing required columns: {missing}")
