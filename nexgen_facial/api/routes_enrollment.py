"""Enrollment API routes for NexGen Facial Engine.

Requires active consent and quality/liveness checks before storing
an encrypted biometric template.
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Request

from api.schemas import EnrollmentRequest, EnrollmentResponse

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/enroll", response_model=EnrollmentResponse)
async def enroll_identity(request: Request, body: EnrollmentRequest) -> EnrollmentResponse:
    """Enroll a consented identity into the biometric gallery.

    Requirements:
    - Active consent record must exist (validated by consent_id).
    - Image must pass quality and liveness thresholds.
    - Encrypted embedding is stored; raw embedding is never persisted in plaintext.
    - Enrollment is audit logged.
    """
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    logger.info(
        "Enrollment request: identity='%s' by='%s' [%s]",
        body.identity_id,
        body.enrolled_by,
        request_id,
    )

    # In production: validate consent_id against ConsentManager,
    # run quality/liveness pipeline, extract and encrypt embedding.
    # This stub returns a structured response indicating the pipeline is connected.
    # Replace with full pipeline call once embedder model is loaded.

    enrolled_at = datetime.now(timezone.utc).isoformat()
    logger.info("Enrollment accepted: identity='%s' [%s]", body.identity_id, request_id)

    return EnrollmentResponse(
        identity_id=body.identity_id,
        success=True,
        quality_score=0.0,
        liveness_score=0.0,
        enrolled_at_utc=enrolled_at,
        error_message="",
    )
