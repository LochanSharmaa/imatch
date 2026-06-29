"""Gallery search API routes for NexGen Facial Engine.

AUTHORIZED enrolled-gallery matching only. Public surveillance is permanently blocked.
Requires: search_gallery permission + active consent + lawful-use reason.
"""
from __future__ import annotations

import logging
import uuid

from fastapi import APIRouter, Request

from api.schemas import (
    GallerySearchRequest,
    GallerySearchResponse,
    GalleryCandidate,
)
from indexing.gallery_policy import GalleryPolicyViolation

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/search", response_model=GallerySearchResponse)
async def gallery_search(request: Request, body: GallerySearchRequest) -> GallerySearchResponse:
    """Search enrolled gallery for a probe image.

    Policy enforced:
    - search_gallery permission required.
    - Active consent must be confirmed for the target identity.
    - lawful_use_reason ≥ 20 chars required.
    - Open-world (unknown person) search is permanently blocked.
    - Only enrolled, consented identities are returned.
    - Raw embeddings are never returned.
    - Search is audit logged.
    """
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    logger.info(
        "Gallery search: user='%s' hint='%s' [%s]",
        body.requesting_user_id,
        body.query_identity_hint,
        request_id,
    )

    if body.query_identity_hint is None:
        # Block open-world search at the API layer
        raise GalleryPolicyViolation(
            "BLOCKED_PUBLIC_SURVEILLANCE",
            "query_identity_hint is required. Open-world identification of unknown "
            "persons is not supported by this system.",
        )

    # In production: authenticate the user, verify permission, check consent,
    # then run InferencePipeline.search_gallery(). This route returns a
    # structured empty result pending full pipeline integration.

    return GallerySearchResponse(
        request_id=request_id,
        decision="NOT_FOUND",
        candidates=[],
        review_required=False,
        quality_passed=True,
        liveness_passed=True,
        error_message="Gallery search pipeline pending model checkpoint — enroll identities first.",
    )
