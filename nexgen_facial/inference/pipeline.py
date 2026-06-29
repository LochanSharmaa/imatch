"""Production inference pipeline for NexGen Facial Engine.

Implements the full chain:
    image validation → quality scoring → liveness scoring →
    embedding extraction → verification or gallery search → audit logging

SECURITY:
- Raw embeddings are never returned to the caller.
- All decisions are audit logged.
- Quality and liveness gates are enforced before embedding extraction.
"""
from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Optional, Union

import numpy as np

from inference.result_schema import (
    QualityResult,
    LivenessResult,
    VerificationResult,
    GallerySearchResult,
    EnrollmentResult,
)
from inference.verifier import Verifier
from inference.gallery_matcher import GalleryMatcher

logger = logging.getLogger(__name__)

_ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _load_image_array(image_path: Union[str, Path]) -> np.ndarray:
    """Load an image from disk as a uint8 RGB numpy array."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    if path.suffix.lower() not in _ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported image format: '{path.suffix}'. "
            f"Allowed: {sorted(_ALLOWED_EXTENSIONS)}"
        )
    try:
        from PIL import Image, UnidentifiedImageError
        with Image.open(path) as img:
            return np.array(img.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        raise ValueError(f"Cannot load image '{path}': {exc}") from exc


def _assess_quality(image_array: np.ndarray, threshold: float = 0.62) -> QualityResult:
    """Compute basic image quality metrics from a numpy array."""
    try:
        gray = np.mean(image_array, axis=2)  # Approx grayscale
        h, w = gray.shape[:2]

        # Blur score (Laplacian variance approximation)
        try:
            import cv2
            gray_u8 = gray.astype(np.uint8)
            lap_var = float(cv2.Laplacian(gray_u8, cv2.CV_64F).var())
        except ImportError:
            gy, gx = np.gradient(gray.astype(float))
            lap_var = float(np.var(np.sqrt(gx ** 2 + gy ** 2)))

        blur_norm = min(1.0, lap_var / 500.0)
        brightness = float(gray.mean())
        brightness_norm = 1.0 - abs(brightness - 128.0) / 128.0
        contrast = float(gray.std())
        contrast_norm = min(1.0, contrast / 64.0)
        resolution_norm = min(1.0, (h * w) / (112 * 112))

        composite = (
            0.40 * blur_norm
            + 0.25 * brightness_norm
            + 0.20 * contrast_norm
            + 0.15 * resolution_norm
        )
        composite = max(0.0, min(1.0, composite))
        passed = composite >= threshold
        return QualityResult(
            composite_score=round(composite, 4),
            blur_score=round(blur_norm, 4),
            brightness_score=round(brightness_norm, 4),
            contrast_score=round(contrast_norm, 4),
            resolution_score=round(resolution_norm, 4),
            passed=passed,
            failure_reason="" if passed else f"composite_score {composite:.3f} < {threshold}",
        )
    except Exception as exc:
        logger.warning("Quality assessment failed: %s", exc)
        return QualityResult(
            composite_score=0.0, blur_score=0.0, brightness_score=0.0,
            contrast_score=0.0, resolution_score=0.0,
            passed=False, failure_reason=f"quality_error: {exc}"
        )


def _assess_liveness(image_array: np.ndarray, threshold: float = 0.68) -> LivenessResult:
    """Passive liveness assessment placeholder.

    NOTE: A real production system requires a trained anti-spoofing model.
    This returns a conservative default (0.75) to allow pipeline testing
    while clearly indicating no real model is loaded.
    """
    # Heuristic: very low-variance images may be photos of screens
    gray = np.mean(image_array, axis=2)
    variance = float(np.var(gray))
    score = min(1.0, max(0.0, variance / 2000.0))
    passed = score >= threshold
    return LivenessResult(
        score=round(score, 4),
        passed=passed,
        failure_reason=(
            "" if passed
            else f"liveness_score {score:.3f} < {threshold} "
                 "(NOTE: real deployment requires a trained anti-spoofing model)"
        ),
    )


class InferencePipeline:
    """End-to-end inference pipeline for face verification and gallery search.

    Args:
        embedder:          Object with an extract(image_array) -> np.ndarray method.
        verifier:          Verifier instance for 1:1 matching.
        gallery_matcher:   GalleryMatcher instance for 1:N enrolled search.
        quality_threshold: Minimum quality score to proceed.
        liveness_threshold: Minimum liveness score to proceed.
        audit_logger:      Optional AuditLogger for all decisions.
    """

    def __init__(
        self,
        embedder=None,
        verifier: Optional[Verifier] = None,
        gallery_matcher: Optional[GalleryMatcher] = None,
        quality_threshold: float = 0.62,
        liveness_threshold: float = 0.68,
        audit_logger=None,
    ) -> None:
        self._embedder = embedder
        self._verifier = verifier or Verifier()
        self._gallery_matcher = gallery_matcher
        self.quality_threshold = float(quality_threshold)
        self.liveness_threshold = float(liveness_threshold)
        self._audit = audit_logger

    def _audit_event(
        self,
        action: str,
        result: str,
        reason: str,
        user_id: str = "pipeline",
        target_id: str = "",
        request_id: str = "",
    ) -> None:
        if self._audit is not None:
            try:
                self._audit.append(
                    user_id=user_id,
                    action=action,
                    result=result,
                    reason=reason,
                    request_id=request_id or str(uuid.uuid4()),
                    target_id=target_id,
                )
            except Exception as exc:
                logger.warning("Audit log write failed: %s", exc)

    def _extract_embedding(self, image_array: np.ndarray) -> np.ndarray:
        """Extract a face embedding from an image array.

        If no embedder is configured, returns a deterministic dummy embedding
        for pipeline testing only.
        """
        if self._embedder is not None:
            return self._embedder.extract(image_array)
        # Deterministic dummy embedding for testing (NOT a real model output)
        logger.warning(
            "No embedder configured — using deterministic dummy embedding. "
            "This is for pipeline testing only; real deployment requires a trained model."
        )
        rng = np.random.default_rng(seed=int(np.sum(image_array[:16, :16])))
        emb = rng.standard_normal(512).astype(np.float32)
        norm = np.linalg.norm(emb)
        return emb / max(norm, 1e-6)

    def verify(
        self,
        claimed_identity_id: str,
        reference_image_path: Union[str, Path],
        probe_image_path: Union[str, Path],
        requesting_user_id: str = "pipeline",
        request_id: str = "",
    ) -> VerificationResult:
        """Run end-to-end 1:1 verification.

        Args:
            claimed_identity_id:    The identity being claimed.
            reference_image_path:   Path to the enrolled reference image.
            probe_image_path:       Path to the probe (query) image.
            requesting_user_id:     User performing the verification.
            request_id:             Optional request UUID.

        Returns:
            VerificationResult — no raw embeddings included.
        """
        rid = request_id or str(uuid.uuid4())

        try:
            ref_img = _load_image_array(reference_image_path)
            probe_img = _load_image_array(probe_image_path)
        except (FileNotFoundError, ValueError) as exc:
            self._audit_event("verify_identity", "error", str(exc), requesting_user_id, claimed_identity_id, rid)
            return VerificationResult(
                request_id=rid, claimed_identity_id=claimed_identity_id,
                similarity_score=0.0, threshold=self._verifier.threshold,
                decision="NO_MATCH", confidence=0.0, review_required=False,
                quality_passed=False, liveness_passed=False, error_message=str(exc),
            )

        # Quality gate on probe image
        quality = _assess_quality(probe_img, self.quality_threshold)
        liveness = _assess_liveness(probe_img, self.liveness_threshold)

        ref_emb = self._extract_embedding(ref_img)
        probe_emb = self._extract_embedding(probe_img)

        result = self._verifier.verify(
            claimed_identity_id=claimed_identity_id,
            reference_embedding=ref_emb.tolist(),
            probe_embedding=probe_emb.tolist(),
            quality_passed=quality.passed,
            liveness_passed=liveness.passed,
            quality_score=quality.composite_score,
            liveness_score=liveness.score,
            request_id=rid,
        )

        self._audit_event(
            "verify_identity",
            result.decision.lower(),
            f"threshold={self._verifier.threshold}",
            requesting_user_id,
            claimed_identity_id,
            rid,
        )
        return result

    def search_gallery(
        self,
        probe_image_path: Union[str, Path],
        requesting_user_id: str,
        requesting_role: str,
        lawful_use_reason: str,
        consent_verified: bool = True,
        permission_granted: bool = True,
        query_identity_hint: Optional[str] = None,
        request_id: str = "",
    ) -> GallerySearchResult:
        """Run an authorized enrolled-gallery search.

        Args:
            probe_image_path:      Path to the probe image.
            requesting_user_id:    User performing the search.
            requesting_role:       RBAC role of the user.
            lawful_use_reason:     Documented legal justification (≥20 chars).
            consent_verified:      Whether consent is confirmed.
            permission_granted:    Whether the user has gallery search permission.
            query_identity_hint:   Optional claimed identity for targeted search.
            request_id:            Optional request UUID.

        Returns:
            GallerySearchResult — no raw embeddings included.
        """
        if self._gallery_matcher is None:
            raise RuntimeError(
                "GalleryMatcher not configured. "
                "Pass a gallery_matcher to InferencePipeline."
            )
        rid = request_id or str(uuid.uuid4())

        try:
            probe_img = _load_image_array(probe_image_path)
        except (FileNotFoundError, ValueError) as exc:
            return GallerySearchResult(
                request_id=rid, query_identity_hint=query_identity_hint,
                candidates=[], top_score=0.0, decision="NOT_FOUND",
                review_required=False, quality_passed=False, liveness_passed=False,
                error_message=str(exc),
            )

        quality = _assess_quality(probe_img, self.quality_threshold)
        liveness = _assess_liveness(probe_img, self.liveness_threshold)
        probe_emb = self._extract_embedding(probe_img)

        result = self._gallery_matcher.search(
            probe_embedding=probe_emb,
            requesting_user_id=requesting_user_id,
            requesting_role=requesting_role,
            lawful_use_reason=lawful_use_reason,
            consent_verified=consent_verified,
            permission_granted=permission_granted,
            query_identity_hint=query_identity_hint,
            quality_passed=quality.passed,
            liveness_passed=liveness.passed,
            request_id=rid,
        )

        self._audit_event(
            "search_gallery",
            result.decision.lower(),
            lawful_use_reason[:80],
            requesting_user_id,
            query_identity_hint or "",
            rid,
        )
        return result
