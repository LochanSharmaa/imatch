"""Structured result types for NexGen Facial Engine inference.

These dataclasses define the schema for all inference outputs.
RAW EMBEDDINGS ARE NEVER INCLUDED in any result object.
All result types are safe to serialize and return through the API.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass(frozen=True)
class QualityResult:
    """Image quality assessment result."""

    composite_score: float    # Overall quality [0, 1]
    blur_score: float         # Sharpness score [0, 1]
    brightness_score: float   # Brightness acceptability [0, 1]
    contrast_score: float     # Contrast quality [0, 1]
    resolution_score: float   # Resolution adequacy [0, 1]
    passed: bool              # Whether quality exceeds threshold
    failure_reason: str       # Empty string if passed


@dataclass(frozen=True)
class LivenessResult:
    """Passive liveness (anti-spoofing) assessment result."""

    score: float              # Liveness probability [0, 1]
    passed: bool              # Whether score exceeds threshold
    failure_reason: str       # Empty string if passed


@dataclass(frozen=True)
class VerificationResult:
    """Result of a 1:1 identity verification request.

    SECURITY: No raw embedding is included in this result.
    """

    request_id: str
    claimed_identity_id: str
    similarity_score: float          # Cosine similarity [0, 1]
    threshold: float                 # Decision threshold used
    decision: str                    # "MATCH" | "NO_MATCH" | "REVIEW_REQUIRED"
    confidence: float                # Calibrated confidence [0, 1]
    review_required: bool            # True if score falls in review band
    quality_passed: bool             # Whether both images met quality threshold
    liveness_passed: bool            # Whether probe image passed liveness check
    error_message: str               # Empty if successful

    def to_api_dict(self) -> dict:
        """Return a dict safe for API serialization (no embeddings)."""
        return {
            "request_id": self.request_id,
            "claimed_identity_id": self.claimed_identity_id,
            "decision": self.decision,
            "confidence": round(self.confidence, 4),
            "review_required": self.review_required,
            "quality_passed": self.quality_passed,
            "liveness_passed": self.liveness_passed,
            "error_message": self.error_message,
        }


@dataclass(frozen=True)
class GalleryMatchResult:
    """One candidate result from an enrolled-gallery search.

    SECURITY: No raw embedding is included.
    """

    identity_id: str
    similarity_score: float
    rank: int
    review_required: bool


@dataclass(frozen=True)
class GallerySearchResult:
    """Result of an authorized enrolled-gallery search.

    SECURITY: No raw embeddings are included.
    """

    request_id: str
    query_identity_hint: Optional[str]    # Claimed identity if provided
    candidates: list[GalleryMatchResult]
    top_score: float
    decision: str                         # "FOUND" | "NOT_FOUND" | "REVIEW_REQUIRED"
    review_required: bool
    quality_passed: bool
    liveness_passed: bool
    error_message: str

    def to_api_dict(self) -> dict:
        """Return a dict safe for API serialization."""
        return {
            "request_id": self.request_id,
            "query_identity_hint": self.query_identity_hint,
            "candidates": [
                {
                    "identity_id": c.identity_id,
                    "score": round(c.similarity_score, 4),
                    "rank": c.rank,
                    "review_required": c.review_required,
                }
                for c in self.candidates
            ],
            "top_score": round(self.top_score, 4) if self.top_score else 0.0,
            "decision": self.decision,
            "review_required": self.review_required,
            "quality_passed": self.quality_passed,
            "liveness_passed": self.liveness_passed,
            "error_message": self.error_message,
        }


@dataclass(frozen=True)
class EnrollmentResult:
    """Result of an identity enrollment request."""

    identity_id: str
    success: bool
    quality_score: float
    liveness_score: float
    enrolled_at_utc: str
    error_message: str
