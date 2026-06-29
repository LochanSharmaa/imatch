"""Verification API routes for NexGen Facial Engine.

1:1 identity verification endpoint. Returns decision, confidence, and review flag.
NEVER returns the raw similarity score or embedding to prevent threshold gaming.
"""
from __future__ import annotations

import logging
import uuid

from fastapi import APIRouter, Request

from api.schemas import VerificationRequest, VerificationResponse
from inference.pipeline import InferencePipeline

logger = logging.getLogger(__name__)
router = APIRouter()

# In production: inject a shared InferencePipeline via FastAPI dependency injection.
# Pipeline is configured at application startup with a loaded model checkpoint.
_pipeline = InferencePipeline()


@router.post("/verify", response_model=VerificationResponse)
async def verify_identity(request: Request, body: VerificationRequest) -> VerificationResponse:
    """Perform 1:1 identity verification.

    - Requires a documented lawful-use reason (≥20 chars).
    - Returns: decision (MATCH/NO_MATCH/REVIEW_REQUIRED), confidence, review flag.
    - Does NOT return the raw similarity score to prevent threshold gaming.
    - Result is audit logged.
    """
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    logger.info(
        "Verification request: claimed_id='%s' user='%s' [%s]",
        body.claimed_identity_id,
        body.requesting_user_id,
        request_id,
    )

    result = _pipeline.verify(
        claimed_identity_id=body.claimed_identity_id,
        reference_image_path=body.reference_image_path,
        probe_image_path=body.probe_image_path,
        requesting_user_id=body.requesting_user_id,
        request_id=request_id,
    )

    # Note: similarity_score is deliberately excluded from the API response
    return VerificationResponse(
        request_id=result.request_id,
        claimed_identity_id=result.claimed_identity_id,
        decision=result.decision,
        confidence=result.confidence,
        review_required=result.review_required,
        quality_passed=result.quality_passed,
        liveness_passed=result.liveness_passed,
        error_message=result.error_message,
    )
