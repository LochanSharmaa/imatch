"""AES-GCM authenticated encryption for NexGen Facial Engine.

Used to protect biometric templates at rest. Never store plaintext embeddings.
All nonces are cryptographically random (never reused).
"""
from __future__ import annotations

import base64
import os
from typing import TypedDict

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

_KEY_BYTES: int = 32  # AES-256
_NONCE_BYTES: int = 12  # 96-bit GCM nonce (NIST recommended)


class EncryptedPayload(TypedDict):
    """Serializable encrypted payload.  Never expose the ciphertext externally."""

    nonce: str   # base64-encoded 12-byte nonce
    ciphertext: str  # base64-encoded ciphertext + GCM tag


def generate_key_b64() -> str:
    """Generate a cryptographically random AES-256 key encoded as base64.

    Returns:
        Base64-encoded 32-byte key string.
    """
    return base64.b64encode(os.urandom(_KEY_BYTES)).decode("utf-8")


def _decode_key(key_b64: str) -> bytes:
    """Decode and validate a base64 AES-256 key.

    Raises:
        ValueError: If the key is not exactly 32 bytes after decoding.
    """
    try:
        raw = base64.b64decode(key_b64)
    except Exception as exc:
        raise ValueError("key_b64 is not valid base64") from exc
    if len(raw) != _KEY_BYTES:
        raise ValueError(
            f"AES-GCM key must be exactly {_KEY_BYTES} bytes "
            f"(got {len(raw)} bytes after decoding)"
        )
    return raw


def encrypt_bytes(
    data: bytes,
    key_b64: str,
    associated_data: bytes = b"",
) -> EncryptedPayload:
    """Encrypt data using AES-256-GCM.

    Args:
        data:            Plaintext bytes to encrypt.
        key_b64:         Base64-encoded 32-byte AES key.
        associated_data: Optional additional authenticated data (AAD).

    Returns:
        EncryptedPayload dict with 'nonce' and 'ciphertext' as base64 strings.

    Raises:
        ValueError: If the key is invalid.
    """
    if not isinstance(data, bytes):
        raise TypeError(f"data must be bytes, got {type(data).__name__}")
    key_bytes = _decode_key(key_b64)
    nonce = os.urandom(_NONCE_BYTES)
    aesgcm = AESGCM(key_bytes)
    ciphertext = aesgcm.encrypt(nonce, data, associated_data or None)
    return EncryptedPayload(
        nonce=base64.b64encode(nonce).decode("utf-8"),
        ciphertext=base64.b64encode(ciphertext).decode("utf-8"),
    )


def decrypt_bytes(
    payload: EncryptedPayload,
    key_b64: str,
    associated_data: bytes = b"",
) -> bytes:
    """Decrypt an AES-256-GCM payload.

    Args:
        payload:         EncryptedPayload dict with 'nonce' and 'ciphertext'.
        key_b64:         Base64-encoded 32-byte AES key.
        associated_data: Must match the value used during encryption.

    Returns:
        Decrypted plaintext bytes.

    Raises:
        ValueError:    If the key is invalid or payload fields are missing.
        cryptography.exceptions.InvalidTag: If decryption fails (tampered data or wrong key).
    """
    try:
        nonce = base64.b64decode(payload["nonce"])
        ciphertext = base64.b64decode(payload["ciphertext"])
    except (KeyError, Exception) as exc:
        raise ValueError(f"Invalid EncryptedPayload format: {exc}") from exc
    if len(nonce) != _NONCE_BYTES:
        raise ValueError(
            f"Expected {_NONCE_BYTES}-byte nonce, got {len(nonce)} bytes"
        )
    key_bytes = _decode_key(key_b64)
    aesgcm = AESGCM(key_bytes)
    return aesgcm.decrypt(nonce, ciphertext, associated_data or None)
