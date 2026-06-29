"""Encrypted biometric template gallery for NexGen Facial Engine.

Stores AES-256-GCM encrypted face embeddings indexed by identity ID.
Raw embeddings are NEVER returned externally — only decrypted within
the protected runtime for comparison operations.

Security model:
- Templates are encrypted with per-identity associated data (AAD).
- The key is loaded from environment (see security/key_manager.py).
- Deletion overwrites and removes the ciphertext.
"""
from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

from security.encryption import encrypt_bytes, decrypt_bytes, EncryptedPayload

logger = logging.getLogger(__name__)

_DEFAULT_STORE: str = "data/encrypted_gallery.json"


class EncryptedGalleryError(Exception):
    """Raised when gallery operations fail."""


class EncryptedGallery:
    """Thread-safe store of AES-256-GCM encrypted biometric templates.

    Each template is stored as an EncryptedPayload keyed by identity_id.
    The identity's ID string is used as associated data (AAD) to bind
    the ciphertext to its owner and prevent ciphertext swapping attacks.
    """

    def __init__(
        self,
        store_path: str | Path = _DEFAULT_STORE,
        key_b64: Optional[str] = None,
    ) -> None:
        self._store_path = Path(store_path)
        self._store_path.parent.mkdir(parents=True, exist_ok=True)
        self._key_b64 = key_b64  # Set via KeyManager in production
        self._lock = threading.Lock()
        self._store: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        if self._store_path.exists():
            try:
                self._store = json.loads(
                    self._store_path.read_text(encoding="utf-8")
                )
                logger.info("Loaded encrypted gallery: %d entries", len(self._store))
            except (json.JSONDecodeError, OSError) as exc:
                logger.error("Encrypted gallery store corrupted: %s", exc)
                self._store = {}

    def _save(self) -> None:
        tmp = self._store_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._store, indent=2), encoding="utf-8")
        tmp.replace(self._store_path)

    def _aad(self, identity_id: str) -> bytes:
        """Return associated data (AAD) bytes for an identity."""
        return f"nexgen-gallery:{identity_id}".encode("utf-8")

    def _require_key(self) -> str:
        if self._key_b64 is None:
            raise EncryptedGalleryError(
                "No encryption key set. Call set_key() with a key from KeyManager."
            )
        return self._key_b64

    def set_key(self, key_b64: str) -> None:
        """Set the AES-256 encryption key (base64-encoded 32 bytes)."""
        self._key_b64 = key_b64

    def store_template(
        self,
        identity_id: str,
        embedding: np.ndarray,
        metadata: Optional[dict] = None,
    ) -> None:
        """Encrypt and store a biometric template for an identity.

        Args:
            identity_id: The enrolled identity's ID string.
            embedding:   1D float32 numpy array (the face embedding).
            metadata:    Optional non-biometric metadata dict.

        Raises:
            EncryptedGalleryError: If the key is not set.
        """
        key = self._require_key()
        vec = np.asarray(embedding, dtype=np.float32)
        raw_bytes = vec.tobytes()
        aad = self._aad(identity_id)
        payload = encrypt_bytes(raw_bytes, key, associated_data=aad)
        entry = {
            "payload": dict(payload),
            "embedding_dim": int(vec.shape[0]),
            "dtype": "float32",
            "stored_at_utc": datetime.now(timezone.utc).isoformat(),
            "metadata": {
                k: v for k, v in (metadata or {}).items()
                if k not in ("embedding", "raw_embedding")
            },
        }
        with self._lock:
            self._store[identity_id] = entry
            self._save()
        logger.info("Stored encrypted template for identity '%s'", identity_id)

    def retrieve_embedding(self, identity_id: str) -> np.ndarray:
        """Decrypt and return the embedding for an identity.

        SECURITY: This method must only be called within the protected
        inference runtime. Never return the result through an API endpoint.

        Args:
            identity_id: The enrolled identity's ID.

        Returns:
            Decrypted float32 numpy array (shape: (embedding_dim,)).

        Raises:
            KeyError:               If the identity is not enrolled.
            EncryptedGalleryError:  If decryption fails.
        """
        key = self._require_key()
        with self._lock:
            entry = self._store.get(identity_id)
        if entry is None:
            raise KeyError(f"Identity '{identity_id}' not found in encrypted gallery")
        try:
            aad = self._aad(identity_id)
            raw_bytes = decrypt_bytes(
                EncryptedPayload(**entry["payload"]),
                key,
                associated_data=aad,
            )
            dim = int(entry["embedding_dim"])
            embedding = np.frombuffer(raw_bytes, dtype=np.float32).reshape(dim)
            return embedding
        except Exception as exc:
            raise EncryptedGalleryError(
                f"Failed to decrypt template for '{identity_id}': {exc}"
            ) from exc

    def delete_identity(self, identity_id: str) -> bool:
        """Securely delete the encrypted template for an identity.

        The ciphertext is overwritten with zeros before removal to aid
        secure deletion (although Python dict removal is the final step).

        Args:
            identity_id: Identity to delete.

        Returns:
            True if deleted, False if not found.
        """
        with self._lock:
            if identity_id not in self._store:
                logger.warning("Identity '%s' not found in gallery — nothing deleted", identity_id)
                return False
            # Overwrite ciphertext with zeroed values before deletion
            entry = self._store[identity_id]
            if "payload" in entry and "ciphertext" in entry["payload"]:
                entry["payload"]["ciphertext"] = "DELETED"
                entry["payload"]["nonce"] = "DELETED"
            del self._store[identity_id]
            self._save()
        logger.info("Deleted encrypted template for identity '%s'", identity_id)
        return True

    def is_enrolled(self, identity_id: str) -> bool:
        """Return True if the identity has an encrypted template."""
        with self._lock:
            return identity_id in self._store

    def list_enrolled_ids(self) -> list[str]:
        """Return all enrolled identity IDs (no embeddings or ciphertexts)."""
        with self._lock:
            return sorted(self._store.keys())

    @property
    def count(self) -> int:
        """Return the number of enrolled identities."""
        with self._lock:
            return len(self._store)
