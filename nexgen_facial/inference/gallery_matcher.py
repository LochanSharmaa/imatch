"""Enrolled gallery matcher for NexGen Facial Engine.

Only searches among enrolled, consented identities.
NEVER performs open-world identification of unknown persons.
Requires a lawful-use reason for every search request.
"""
from __future__ import annotations

import logging
import uuid
from typing import Optional, Sequence

import numpy as np

from indexing.gallery_policy import GalleryPolicy, GallerySearchRequest
from inference.result_schema import GalleryMatchResult, GallerySearchResult

logger = logging.getLogger(__name__)


class GalleryMatcher:
    """Matches a probe embedding against enrolled gallery identities.

    POLICY: Only consented, enrolled identities are searched.
    No public/open-world identification is permitted.

    Args:
        faiss_index:        FaissGalleryIndex with enrolled embeddings.
        gallery_policy:     GalleryPolicy enforcement object.
        threshold:          Minimum cosine similarity for a valid match.
        review_lower:       Score below which a match is routed to review.
        review_upper:       Score above which a match is auto-approved.
        top_k:              Maximum number of candidates to return.
    """

    def __init__(
        self,
        faiss_index,
        gallery_policy: Optional[GalleryPolicy] = None,
        threshold: float = 0.54,
        review_lower: float = 0.42,
        review_upper: float = 0.58,
        top_k: int = 5,
    ) -> None:
        self._index = faiss_index
        self._policy = gallery_policy or GalleryPolicy()
        self.threshold = float(threshold)
        self.review_lower = float(review_lower)
        self.review_upper = float(review_upper)
        self.top_k = int(top_k)

    def search(
        self,
        probe_embedding: np.ndarray,
        requesting_user_id: str,
        requesting_role: str,
        lawful_use_reason: str,
        consent_verified: bool,
        permission_granted: bool,
        query_identity_hint: Optional[str] = None,
        quality_passed: bool = True,
        liveness_passed: bool = True,
        request_id: str = "",
    ) -> GallerySearchResult:
        """Search the enrolled gallery for a probe embedding.

        Args:
            probe_embedding:      Query embedding (numpy array).
            requesting_user_id:   ID of the operator making the request.
            requesting_role:      RBAC role of the operator.
            lawful_use_reason:    Documented reason for this search (≥20 chars).
            consent_verified:     Whether consent has been confirmed.
            permission_granted:   Whether the operator has search_gallery permission.
            query_identity_hint:  Optional known identity claim (for 1:N targeted search).
            quality_passed:       Whether probe image met quality threshold.
            liveness_passed:      Whether probe image passed liveness check.
            request_id:           Optional request UUID for audit tracing.

        Returns:
            GallerySearchResult (no raw embeddings).

        Raises:
            GalleryPolicyViolation: If any policy rule is violated.
        """
        rid = request_id or str(uuid.uuid4())

        # Policy check — raises if any rule is violated
        policy_req = GallerySearchRequest(
            requesting_user_id=requesting_user_id,
            requesting_role=requesting_role,
            claimed_identity_id=query_identity_hint,
            lawful_use_reason=lawful_use_reason,
            consent_verified=consent_verified,
            permission_granted=permission_granted,
            is_open_world_search=query_identity_hint is None,
        )
        self._policy.check_request(policy_req)

        # Quality / liveness gates
        if not quality_passed:
            return GallerySearchResult(
                request_id=rid,
                query_identity_hint=query_identity_hint,
                candidates=[],
                top_score=0.0,
                decision="NO_MATCH",
                review_required=False,
                quality_passed=False,
                liveness_passed=liveness_passed,
                error_message="Probe image failed quality gate",
            )
        if not liveness_passed:
            return GallerySearchResult(
                request_id=rid,
                query_identity_hint=query_identity_hint,
                candidates=[],
                top_score=0.0,
                decision="NO_MATCH",
                review_required=False,
                quality_passed=True,
                liveness_passed=False,
                error_message="Probe image failed liveness check",
            )

        # FAISS search
        raw_results = self._index.search(
            query_embedding=probe_embedding,
            top_k=self.top_k,
            threshold=self.threshold,
        )

        candidates: list[GalleryMatchResult] = []
        for r in raw_results:
            score = float(r["score"])
            review = self.review_lower <= score <= self.review_upper
            candidates.append(
                GalleryMatchResult(
                    identity_id=str(r["identity_id"]),
                    similarity_score=round(score, 6),
                    rank=int(r["rank"]),
                    review_required=review,
                )
            )

        top_score = candidates[0].similarity_score if candidates else 0.0
        review_required = any(c.review_required for c in candidates)

        if not candidates:
            decision = "NOT_FOUND"
        elif review_required:
            decision = "REVIEW_REQUIRED"
        else:
            decision = "FOUND"

        logger.info(
            "Gallery search: user='%s' candidates=%d top_score=%.4f decision=%s",
            requesting_user_id,
            len(candidates),
            top_score,
            decision,
        )

        return GallerySearchResult(
            request_id=rid,
            query_identity_hint=query_identity_hint,
            candidates=candidates,
            top_score=top_score,
            decision=decision,
            review_required=review_required,
            quality_passed=True,
            liveness_passed=True,
            error_message="",
        )
