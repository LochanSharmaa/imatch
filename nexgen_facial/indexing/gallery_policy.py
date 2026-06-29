"""Gallery policy enforcement for NexGen Facial Engine.

Blocks unauthorized gallery operations before they reach the index.
All policy checks must pass before any embedding is retrieved or searched.

POLICY RULES:
1. Public surveillance mode is permanently blocked.
2. Unknown-person tracking is permanently blocked.
3. A lawful-use reason string (≥ 20 characters) is required.
4. Active consent must be confirmed before the search.
5. The requesting principal must have search_gallery permission.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

_MIN_REASON_LENGTH: int = 20  # Characters required for a meaningful reason


class GalleryPolicyViolation(Exception):
    """Raised when a gallery request violates policy."""

    def __init__(self, reason_code: str, detail: str) -> None:
        self.reason_code = reason_code
        self.detail = detail
        super().__init__(f"[{reason_code}] {detail}")


@dataclass(frozen=True)
class GallerySearchRequest:
    """Parameters for a gallery search request."""

    requesting_user_id: str
    requesting_role: str
    claimed_identity_id: Optional[str]   # For 1:N targeted search
    lawful_use_reason: str
    consent_verified: bool
    permission_granted: bool
    is_open_world_search: bool           # True = searching for unknown person


class GalleryPolicy:
    """Enforces lawful-use policy on gallery search operations.

    This class acts as a mandatory gate. The inference pipeline must
    call check_request() and receive no exception before proceeding.
    """

    def check_request(self, request: GallerySearchRequest) -> None:
        """Validate a gallery search request against all policy rules.

        Args:
            request: The GallerySearchRequest to validate.

        Raises:
            GalleryPolicyViolation: If any policy rule is violated.
        """
        # RULE 1: Block public / open-world surveillance entirely
        if request.is_open_world_search:
            raise GalleryPolicyViolation(
                "BLOCKED_PUBLIC_SURVEILLANCE",
                "This system does not support open-world search or identification "
                "of unknown persons. Only enrolled consented identities may be matched.",
            )

        # RULE 2: Require explicit permission
        if not request.permission_granted:
            raise GalleryPolicyViolation(
                "PERMISSION_DENIED",
                f"User '{request.requesting_user_id}' (role='{request.requesting_role}') "
                "does not have search_gallery permission.",
            )

        # RULE 3: Require active consent
        if not request.consent_verified:
            raise GalleryPolicyViolation(
                "CONSENT_REQUIRED",
                "Active consent has not been verified for the target identity. "
                "Gallery search requires confirmed active consent.",
            )

        # RULE 4: Require a meaningful lawful-use reason
        reason = (request.lawful_use_reason or "").strip()
        if len(reason) < _MIN_REASON_LENGTH:
            raise GalleryPolicyViolation(
                "INSUFFICIENT_REASON",
                f"lawful_use_reason must be at least {_MIN_REASON_LENGTH} characters. "
                f"Provided: '{reason[:50]}' ({len(reason)} chars).",
            )

        # RULE 5: Reject obviously invalid patterns in reason string
        if re.fullmatch(r"[a-zA-Z0-9\s]{1,10}", reason):
            raise GalleryPolicyViolation(
                "REASON_TOO_GENERIC",
                "lawful_use_reason is too generic. Provide a specific operational justification.",
            )

        logger.info(
            "Gallery policy check passed: user='%s' reason='%.40s...'",
            request.requesting_user_id,
            reason,
        )

    def block_surveillance_mode(self) -> None:
        """Explicitly raise if this method is called — surveillance is never permitted."""
        raise GalleryPolicyViolation(
            "BLOCKED_SURVEILLANCE_MODE",
            "Public surveillance / mass identification mode is permanently disabled. "
            "This system only supports authorized 1:1 verification and enrolled-gallery matching.",
        )

    def block_unknown_tracking(self) -> None:
        """Raise to block any attempt to track unknown persons."""
        raise GalleryPolicyViolation(
            "BLOCKED_UNKNOWN_TRACKING",
            "Tracking of unknown or non-consenting persons is permanently disabled.",
        )
