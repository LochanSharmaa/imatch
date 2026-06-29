"""Pydantic request/response schemas for NexGen Facial Engine API.

RAW BIOMETRIC EMBEDDINGS ARE NEVER INCLUDED IN ANY RESPONSE SCHEMA.
All schemas validate inputs strictly to prevent injection and abuse.
"""
from __future__ import annotations

import re
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Enrollment
# ---------------------------------------------------------------------------

class EnrollmentRequest(BaseModel):
    identity_id: str = Field(
        ...,
        min_length=3,
        max_length=128,
        description="Unique identity identifier (alphanumeric, hyphens, underscores)",
    )
    image_path: str = Field(..., min_length=5, description="Path to the face image")
    consent_id: str = Field(..., min_length=8, description="UUID of the active consent record")
    lawful_basis: str = Field(..., min_length=8, description="Accepted lawful basis string")
    enrolled_by: str = Field(..., min_length=2, description="Operator user ID")

    @field_validator("identity_id")
    @classmethod
    def validate_identity_id(cls, v: str) -> str:
        if not re.fullmatch(r"[a-zA-Z0-9_\-\.]{3,128}", v):
            raise ValueError(
                "identity_id must contain only alphanumeric characters, hyphens, "
                "underscores, or dots (3–128 chars)"
            )
        return v


class EnrollmentResponse(BaseModel):
    identity_id: str
    success: bool
    quality_score: float
    liveness_score: float
    enrolled_at_utc: str
    error_message: str = ""


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

class VerificationRequest(BaseModel):
    claimed_identity_id: str = Field(..., min_length=3, max_length=128)
    reference_image_path: str = Field(..., min_length=5)
    probe_image_path: str = Field(..., min_length=5)
    lawful_reason: str = Field(
        ...,
        min_length=20,
        max_length=500,
        description="Documented lawful-use reason for this verification",
    )
    requesting_user_id: str = Field(..., min_length=2)

    @field_validator("claimed_identity_id")
    @classmethod
    def validate_identity(cls, v: str) -> str:
        if not re.fullmatch(r"[a-zA-Z0-9_\-\.]{3,128}", v):
            raise ValueError("claimed_identity_id contains invalid characters")
        return v


class VerificationResponse(BaseModel):
    request_id: str
    claimed_identity_id: str
    decision: str                  # MATCH | NO_MATCH | REVIEW_REQUIRED
    confidence: float
    review_required: bool
    quality_passed: bool
    liveness_passed: bool
    error_message: str = ""
    # NOTE: similarity_score is intentionally NOT included to prevent threshold gaming


# ---------------------------------------------------------------------------
# Gallery Search
# ---------------------------------------------------------------------------

class GallerySearchRequest(BaseModel):
    probe_image_path: str = Field(..., min_length=5)
    lawful_use_reason: str = Field(
        ...,
        min_length=20,
        max_length=500,
        description="Specific lawful justification for gallery search",
    )
    requesting_user_id: str = Field(..., min_length=2)
    query_identity_hint: Optional[str] = Field(
        None,
        description="Optional claimed identity for targeted search (required to prevent open-world search)",
    )
    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("lawful_use_reason")
    @classmethod
    def validate_reason(cls, v: str) -> str:
        if len(v.strip()) < 20:
            raise ValueError("lawful_use_reason must be at least 20 non-whitespace characters")
        return v.strip()


class GalleryCandidate(BaseModel):
    identity_id: str
    score: float
    rank: int
    review_required: bool


class GallerySearchResponse(BaseModel):
    request_id: str
    decision: str                    # FOUND | NOT_FOUND | REVIEW_REQUIRED
    candidates: List[GalleryCandidate]
    review_required: bool
    quality_passed: bool
    liveness_passed: bool
    error_message: str = ""


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------

class AuditQueryRequest(BaseModel):
    user_id: Optional[str] = None
    action: Optional[str] = None
    result: Optional[str] = None
    target_id: Optional[str] = None
    since: Optional[str] = None  # ISO-8601
    until: Optional[str] = None  # ISO-8601
    limit: int = Field(default=100, ge=1, le=5000)


class AuditExportRequest(BaseModel):
    output_format: str = Field(default="json", pattern=r"^(json|csv)$")
    user_id: Optional[str] = None
    action: Optional[str] = None
    since: Optional[str] = None
    until: Optional[str] = None


class AuditExportResponse(BaseModel):
    exported_records: int
    output_path: str
    format: str


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    version: str = "1.0.0"
    safe_use_notice: str = (
        "This system is for authorized consent-based 1:1 verification "
        "and enrolled-gallery matching only."
    )
