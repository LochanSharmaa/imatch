"""Role-based access control permission definitions for NexGen Facial Engine.

All permissions are defined here. Roles are mapped to sets of permission strings.
Never expose raw biometric data or allow gallery search without explicit permission.
"""
from __future__ import annotations

from typing import FrozenSet

# ---------------------------------------------------------------------------
# Permission name constants
# ---------------------------------------------------------------------------
ENROLL_IDENTITY: str = "enroll_identity"
VERIFY_IDENTITY: str = "verify_identity"
SEARCH_GALLERY: str = "search_gallery"
APPROVE_SENSITIVE_MATCH: str = "approve_sensitive_match"
EXPORT_AUDIT: str = "export_audit"
DELETE_BIOMETRIC: str = "delete_biometric"
MANAGE_USERS: str = "manage_users"
MANAGE_THRESHOLDS: str = "manage_thresholds"
READ_AUDIT: str = "read_audit"
QUALITY_CHECK: str = "quality_check"
ADMIN: str = "admin"  # Super-admin permission — admin role only

ALL_PERMISSIONS: FrozenSet[str] = frozenset(
    {
        ENROLL_IDENTITY,
        VERIFY_IDENTITY,
        SEARCH_GALLERY,
        APPROVE_SENSITIVE_MATCH,
        EXPORT_AUDIT,
        DELETE_BIOMETRIC,
        MANAGE_USERS,
        MANAGE_THRESHOLDS,
        READ_AUDIT,
        QUALITY_CHECK,
        ADMIN,
    }
)

# ---------------------------------------------------------------------------
# Role → permission mapping
# ---------------------------------------------------------------------------
ROLE_PERMISSIONS: dict[str, FrozenSet[str]] = {
    "admin": frozenset(ALL_PERMISSIONS),
    "reviewer": frozenset(
        {
            VERIFY_IDENTITY,
            APPROVE_SENSITIVE_MATCH,
            READ_AUDIT,
            QUALITY_CHECK,
        }
    ),
    "operator": frozenset(
        {
            ENROLL_IDENTITY,
            VERIFY_IDENTITY,
            QUALITY_CHECK,
        }
    ),
    "auditor": frozenset(
        {
            READ_AUDIT,
            EXPORT_AUDIT,
        }
    ),
    "read_only": frozenset(
        {
            QUALITY_CHECK,
        }
    ),
}

VALID_ROLES: FrozenSet[str] = frozenset(ROLE_PERMISSIONS.keys())


def has_permission(role: str, permission: str) -> bool:
    """Return True if the given role includes the requested permission."""
    return permission in ROLE_PERMISSIONS.get(role, frozenset())


def list_permissions_for_role(role: str) -> FrozenSet[str]:
    """Return the full set of permissions for a role."""
    return ROLE_PERMISSIONS.get(role, frozenset())
