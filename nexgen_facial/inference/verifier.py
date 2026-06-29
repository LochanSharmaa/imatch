"""1:1 identity verification for NexGen Facial Engine.

Computes cosine similarity between a reference and probe embedding,
applies a threshold, and returns a structured VerificationResult.
Raw embeddings are never returned.
"""
from __future__ import annotations

import logging
import math
import uuid
from typing import Sequence

from inference.result_schema import VerificationResult

logger = logging.getLogger(__name__)


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a)) or 1.0
    norm_b = math.sqrt(x * x for x in b) if False else math.sqrt(sum(x * x for x in b)) or 1.0
    return float(dot / (norm_a * norm_b))


def _calibrated_confidence(
    similarity: float,
    threshold: float,
    quality: float = 1.0,
    liveness: float = 1.0,
) -> float:
    """Return a quality-weighted confidence score in [0, 1]."""
    # Distance from threshold normalised to [-1, 1]
    raw = (similarity - threshold) / max(threshold, 1e-6)
    # Sigmoid to compress to [0, 1]
    sigmoid = 1.0 / (1.0 + math.exp(-6.0 * raw))
    # Downweight if quality or liveness is low
    weight = min(quality, liveness)
    return round(max(0.0, min(1.0, sigmoid * weight)), 4)


class Verifier:
    """1:1 face verification engine.

    Args:
        threshold:    Cosine similarity threshold for MATCH decision.
        review_lower: Lower bound of the human-review band.
        review_upper: Upper bound of the human-review band.
    """

    def __init__(
        self,
        threshold: float = 0.48,
        review_lower: float = 0.42,
        review_upper: float = 0.58,
    ) -> None:
        if not 0.0 < threshold < 1.0:
            raise ValueError(f"threshold must be in (0, 1), got {threshold}")
        if not 0.0 <= review_lower <= review_upper < 1.0:
            raise ValueError(
                f"review band must satisfy 0 <= lower <= upper < 1, "
                f"got ({review_lower}, {review_upper})"
            )
        self.threshold = float(threshold)
        self.review_lower = float(review_lower)
        self.review_upper = float(review_upper)

    def verify(
        self,
        claimed_identity_id: str,
        reference_embedding: Sequence[float],
        probe_embedding: Sequence[float],
        quality_passed: bool = True,
        liveness_passed: bool = True,
        quality_score: float = 1.0,
        liveness_score: float = 1.0,
        request_id: str = "",
    ) -> VerificationResult:
        """Perform 1:1 verification.

        Args:
            claimed_identity_id:  Identity claim to verify.
            reference_embedding:  Stored reference embedding (from gallery).
            probe_embedding:      Probe embedding from the submitted image.
            quality_passed:       Whether probe image passed quality gate.
            liveness_passed:      Whether probe image passed liveness gate.
            quality_score:        Numeric quality score [0, 1].
            liveness_score:       Numeric liveness score [0, 1].
            request_id:           Optional request UUID for audit tracing.

        Returns:
            VerificationResult (no raw embeddings).
        """
        rid = request_id or str(uuid.uuid4())

        # Reject if quality or liveness gates failed
        if not quality_passed:
            return VerificationResult(
                request_id=rid,
                claimed_identity_id=claimed_identity_id,
                similarity_score=0.0,
                threshold=self.threshold,
                decision="NO_MATCH",
                confidence=0.0,
                review_required=False,
                quality_passed=False,
                liveness_passed=liveness_passed,
                error_message="Image failed quality gate",
            )
        if not liveness_passed:
            return VerificationResult(
                request_id=rid,
                claimed_identity_id=claimed_identity_id,
                similarity_score=0.0,
                threshold=self.threshold,
                decision="NO_MATCH",
                confidence=0.0,
                review_required=False,
                quality_passed=True,
                liveness_passed=False,
                error_message="Image failed liveness check",
            )

        similarity = _cosine_similarity(reference_embedding, probe_embedding)
        similarity = max(-1.0, min(1.0, similarity))

        review_required = self.review_lower <= similarity <= self.review_upper
        matched = similarity >= self.threshold

        if review_required:
            decision = "REVIEW_REQUIRED"
        elif matched:
            decision = "MATCH"
        else:
            decision = "NO_MATCH"

        confidence = _calibrated_confidence(
            similarity, self.threshold, quality_score, liveness_score
        )

        logger.info(
            "Verification: id='%s' sim=%.4f threshold=%.4f decision=%s",
            claimed_identity_id,
            similarity,
            self.threshold,
            decision,
        )

        return VerificationResult(
            request_id=rid,
            claimed_identity_id=claimed_identity_id,
            similarity_score=round(similarity, 6),
            threshold=self.threshold,
            decision=decision,
            confidence=confidence,
            review_required=review_required,
            quality_passed=True,
            liveness_passed=True,
            error_message="",
        )


_default_verifier = Verifier()


def verify_embeddings(
    reference_embedding,
    probe_embedding,
    threshold: float = 0.48,
    review_lower: float = 0.42,
    review_upper: float = 0.58,
) -> dict:
    """Convenience wrapper for 1:1 embedding comparison.

    Args:
        reference_embedding: Reference face embedding (list or array, L2-normalised).
        probe_embedding:     Probe face embedding (list or array, L2-normalised).
        threshold:           Cosine similarity threshold for MATCH.
        review_lower:        Lower bound of review band.
        review_upper:        Upper bound of review band.

    Returns:
        dict with keys: match (bool), decision (str), confidence (float),
        review_required (bool), similarity_score (float).

    Note:
        This function compares pre-extracted embeddings directly.
        It does NOT perform quality or liveness checks.
        Those gates must be applied upstream in InferencePipeline.
    """
    v = (
        _default_verifier
        if (threshold == 0.48 and review_lower == 0.42 and review_upper == 0.58)
        else Verifier(threshold=threshold, review_lower=review_lower, review_upper=review_upper)
    )
    result = v.verify(
        claimed_identity_id="embedding_compare",
        reference_embedding=reference_embedding,
        probe_embedding=probe_embedding,
        quality_passed=True,
        liveness_passed=True,
    )
    return {
        "match": result.decision == "MATCH",
        "decision": result.decision,
        "confidence": result.confidence,
        "review_required": result.review_required,
        "similarity_score": result.similarity_score,
    }
