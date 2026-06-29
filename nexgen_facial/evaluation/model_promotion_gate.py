"""Promotion gate that prevents unvalidated checkpoints from reaching production."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PromotionCriteria:
    max_eer: float = 0.02
    min_tar_at_far_1e_4: float = 0.92
    min_tar_at_far_1e_5: float = 0.85
    require_bias_report: bool = True
    require_quality_bucket_report: bool = True
    require_model_card: bool = True


class ModelPromotionGate:
    """Checks benchmark artifacts before model export/deployment."""

    def __init__(self, criteria: PromotionCriteria | None = None) -> None:
        self.criteria = criteria or PromotionCriteria()

    def evaluate(self, report_json: str | Path, artifacts_dir: str | Path) -> dict[str, object]:
        report = json.loads(Path(report_json).read_text(encoding="utf-8"))
        artifacts = Path(artifacts_dir)
        failures: list[str] = []
        eer = float(report.get("eer", {}).get("eer", 1.0))
        if eer > self.criteria.max_eer:
            failures.append(f"eer_above_limit:{eer}")
        tar_at_far = report.get("tar_at_far", {})
        tar_1e_4 = float(tar_at_far.get("0.0001", {}).get("tar", 0.0))
        tar_1e_5 = float(tar_at_far.get("1e-05", tar_at_far.get("0.00001", {})).get("tar", 0.0))
        if tar_1e_4 < self.criteria.min_tar_at_far_1e_4:
            failures.append(f"tar_at_far_1e_4_below_limit:{tar_1e_4}")
        if tar_1e_5 < self.criteria.min_tar_at_far_1e_5:
            failures.append(f"tar_at_far_1e_5_below_limit:{tar_1e_5}")
        if self.criteria.require_bias_report and not (artifacts / "bias_report.json").exists():
            failures.append("missing_bias_report")
        if self.criteria.require_quality_bucket_report and not (artifacts / "quality_bucket_report.json").exists():
            failures.append("missing_quality_bucket_report")
        if self.criteria.require_model_card and not (artifacts / "model_card.md").exists():
            failures.append("missing_model_card")
        return {"approved_for_production": not failures, "failures": failures}
