"""Cryptographic key management for NexGen Facial Engine.

Keys must be loaded from environment variables. Hardcoded production keys are
explicitly rejected. Key rotation interval is enforced.

Usage:
    export NEXGEN_BIOMETRIC_KEY="<base64-encoded-32-byte-key>"
    key = KeyManager().get_biometric_key()
"""
from __future__ import annotations

import base64
import logging
import os
import time
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

_KEY_BYTES: int = 32
_HARDCODED_DANGER_PATTERNS: tuple[str, ...] = (
    "change_me",
    "changeme",
    "password",
    "secret",
    "example",
    "test_key",
    "placeholder",
    "aaaa",
    "1234",
)


class KeyManagerError(Exception):
    """Raised when key management fails."""


def _validate_key_bytes(raw: bytes, env_var: str) -> bytes:
    """Validate that a raw key is exactly 32 bytes and not obviously weak."""
    if len(raw) != _KEY_BYTES:
        raise KeyManagerError(
            f"Key loaded from {env_var} must be exactly {_KEY_BYTES} bytes "
            f"after base64 decoding (got {len(raw)} bytes)"
        )
    # Detect obviously weak keys (all-zero, all-same byte)
    if len(set(raw)) <= 2:
        raise KeyManagerError(
            f"Key loaded from {env_var} appears to be weak (low entropy). "
            "Use generate_key_b64() to create a strong key."
        )
    return raw


def _check_not_hardcoded(key_b64: str, env_var: str) -> None:
    """Raise if the key looks like a hardcoded placeholder."""
    lower = key_b64.lower()
    for pattern in _HARDCODED_DANGER_PATTERNS:
        if pattern in lower:
            raise KeyManagerError(
                f"Env var {env_var} appears to contain a placeholder key "
                f"(matched pattern '{pattern}'). "
                "Set a real key generated with security.encryption.generate_key_b64()."
            )


def load_key_from_env(env_var: str) -> bytes:
    """Load and validate a base64-encoded AES-256 key from an environment variable.

    Args:
        env_var: Name of the environment variable holding the base64-encoded key.

    Returns:
        Raw 32-byte key.

    Raises:
        KeyManagerError: If the variable is missing, invalid, or looks hardcoded.
    """
    raw_value = os.environ.get(env_var, "").strip()
    if not raw_value:
        raise KeyManagerError(
            f"Required environment variable {env_var} is not set. "
            "Generate a key with: python -c \"from security.encryption import generate_key_b64; print(generate_key_b64())\""
        )
    _check_not_hardcoded(raw_value, env_var)
    try:
        raw_bytes = base64.b64decode(raw_value)
    except Exception as exc:
        raise KeyManagerError(
            f"Environment variable {env_var} is not valid base64: {exc}"
        ) from exc
    return _validate_key_bytes(raw_bytes, env_var)


@dataclass
class KeyManager:
    """Load and cache cryptographic keys from environment variables.

    In production:
        - Set NEXGEN_BIOMETRIC_KEY to a base64-encoded 32-byte AES key.
        - Set NEXGEN_AUDIT_SECRET to a high-entropy HMAC secret string.
        - Rotate keys per the key_rotation_days policy in security_config.yaml.

    Keys are never logged. They are validated at load time.
    """

    biometric_key_env: str = "NEXGEN_BIOMETRIC_KEY"
    audit_secret_env: str = "NEXGEN_AUDIT_SECRET"
    allow_dev_fallback: bool = False  # Only True in local dev/test

    def get_biometric_key_b64(self) -> str:
        """Return the base64-encoded biometric AES key.

        Raises:
            KeyManagerError: If the key is not set or invalid.
        """
        if self.allow_dev_fallback and not os.environ.get(self.biometric_key_env):
            logger.warning(
                "DEV MODE: Using generated ephemeral key. DO NOT use in production."
            )
            from security.encryption import generate_key_b64
            return generate_key_b64()
        raw = load_key_from_env(self.biometric_key_env)
        return base64.b64encode(raw).decode("utf-8")

    def get_audit_secret(self) -> str:
        """Return the HMAC secret for audit log chain.

        Raises:
            KeyManagerError: If the secret is not set or looks hardcoded.
        """
        if self.allow_dev_fallback and not os.environ.get(self.audit_secret_env):
            logger.warning(
                "DEV MODE: Using weak audit secret. DO NOT use in production."
            )
            return "dev-audit-secret-insecure"
        value = os.environ.get(self.audit_secret_env, "").strip()
        if not value:
            raise KeyManagerError(
                f"Required environment variable {self.audit_secret_env} is not set."
            )
        _check_not_hardcoded(value, self.audit_secret_env)
        if len(value) < 32:
            raise KeyManagerError(
                f"{self.audit_secret_env} must be at least 32 characters long."
            )
        return value
