"""Access control enforcement for NexGen Facial Engine.

Provides Principal dataclass and require_permission guard. Every API handler
that touches biometric data or audit records must call require_permission()
before proceeding.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from security.permissions import has_permission, VALID_ROLES

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Principal:
    """Represents an authenticated system user or service account."""

    user_id: str
    role: str
    active: bool = True
    display_name: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.user_id or not self.user_id.strip():
            raise ValueError("Principal.user_id must be a non-empty string")
        if self.role not in VALID_ROLES:
            raise ValueError(
                f"Principal.role '{self.role}' is not a valid role. "
                f"Valid roles: {sorted(VALID_ROLES)}"
            )


class AccessDeniedError(PermissionError):
    """Raised when a principal lacks the required permission."""

    def __init__(self, user_id: str, role: str, permission: str) -> None:
        self.user_id = user_id
        self.role = role
        self.permission = permission
        super().__init__(
            f"Access denied: user '{user_id}' with role '{role}' "
            f"does not have permission '{permission}'"
        )


def require_permission(principal: Principal, permission: str) -> None:
    """Raise AccessDeniedError if the principal cannot perform the action.

    Args:
        principal: The authenticated principal making the request.
        permission: The permission string required (use constants from permissions.py).

    Raises:
        AccessDeniedError: If the principal is inactive or lacks the permission.
    """
    if not principal.active:
        logger.warning(
            "Access denied: inactive principal '%s' attempted '%s'",
            principal.user_id,
            permission,
        )
        raise AccessDeniedError(principal.user_id, principal.role, permission)

    if not has_permission(principal.role, permission):
        logger.warning(
            "Access denied: user '%s' (role='%s') lacks permission '%s'",
            principal.user_id,
            principal.role,
            permission,
        )
        raise AccessDeniedError(principal.user_id, principal.role, permission)

    logger.debug(
        "Access granted: user '%s' (role='%s') → '%s'",
        principal.user_id,
        principal.role,
        permission,
    )


def check_permission(principal: Principal, permission: str) -> bool:
    """Return True if the principal has the permission, False otherwise."""
    return principal.active and has_permission(principal.role, permission)
