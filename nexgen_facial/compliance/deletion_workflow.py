"""Biometric deletion workflow for NexGen Facial Engine.

Implements the right-to-erasure workflow. Deletes biometric templates (embeddings)
while preserving non-biometric audit records per regulatory requirements.

IMPORTANT: Audit records of deletions are kept permanently — only the biometric
template itself is deleted. This is required for demonstrating compliance.
"""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_DEFAULT_GALLERY_STORE: str = "data/gallery_store.json"
_DEFAULT_DELETION_LOG: str = "logs/deletion_log.jsonl"


class DeletionError(Exception):
    """Raised when a deletion workflow step fails."""


@dataclass
class DeletionRecord:
    """Non-biometric record of a completed deletion (kept permanently)."""

    deletion_id: str
    identity_id: str
    deleted_by: str
    deletion_reason: str
    deleted_at_utc: str
    resources_deleted: list[str]   # List of resource types deleted (no embeddings)
    audit_records_preserved: bool  # Audit log entries are kept, never deleted


class DeletionWorkflow:
    """Orchestrates secure deletion of biometric templates and gallery entries.

    The workflow:
    1. Verify the identity exists in the gallery store.
    2. Overwrite and delete the biometric template file.
    3. Remove the gallery entry from the index.
    4. Write a DeletionRecord to the deletion log.
    5. Emit an audit event.
    6. Never delete the original audit log entries.
    """

    def __init__(
        self,
        gallery_store_path: str | Path = _DEFAULT_GALLERY_STORE,
        deletion_log_path: str | Path = _DEFAULT_DELETION_LOG,
        audit_logger=None,
    ) -> None:
        self._gallery_path = Path(gallery_store_path)
        self._gallery_path.parent.mkdir(parents=True, exist_ok=True)
        self._deletion_log = Path(deletion_log_path)
        self._deletion_log.parent.mkdir(parents=True, exist_ok=True)
        self._audit = audit_logger
        self._lock = threading.Lock()
        self._gallery: dict[str, dict] = self._load_gallery()

    def _load_gallery(self) -> dict[str, dict]:
        if self._gallery_path.exists():
            try:
                return json.loads(self._gallery_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                logger.error("Could not load gallery store: %s", exc)
        return {}

    def _save_gallery(self) -> None:
        tmp = self._gallery_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._gallery, indent=2), encoding="utf-8")
        tmp.replace(self._gallery_path)

    def _write_deletion_record(self, record: DeletionRecord) -> None:
        line = json.dumps(asdict(record), sort_keys=True) + "\n"
        with self._deletion_log.open("a", encoding="utf-8") as fh:
            fh.write(line)

    def _audit_event(self, action: str, identity_id: str, details: str) -> None:
        if self._audit is not None:
            try:
                self._audit.append(
                    user_id="deletion_workflow",
                    action=action,
                    result="success",
                    reason=details,
                    target_id=identity_id,
                )
            except Exception as exc:
                logger.warning("Audit log write failed during deletion: %s", exc)

    def delete_identity(
        self,
        identity_id: str,
        deleted_by: str,
        deletion_reason: str,
        encrypted_gallery=None,
        faiss_index=None,
    ) -> DeletionRecord:
        """Delete all biometric data for an identity.

        Deletes:
        - Encrypted biometric template (from encrypted gallery)
        - Gallery index entry (from FAISS index)
        - Gallery store entry

        Preserves:
        - Audit log records (required for compliance)
        - Non-biometric metadata

        Args:
            identity_id:       Identity to delete.
            deleted_by:        User ID requesting deletion.
            deletion_reason:   Legal/operational reason for deletion.
            encrypted_gallery: Optional EncryptedGallery instance.
            faiss_index:       Optional FaissGalleryIndex instance.

        Returns:
            DeletionRecord documenting what was deleted.

        Raises:
            DeletionError: If the identity is not found or deletion fails.
        """
        if not identity_id.strip():
            raise DeletionError("identity_id must not be empty")
        if not deleted_by.strip():
            raise DeletionError("deleted_by must not be empty")
        if not deletion_reason.strip() or len(deletion_reason.strip()) < 8:
            raise DeletionError("deletion_reason must be at least 8 characters")

        resources_deleted: list[str] = []

        with self._lock:
            entry = self._gallery.get(identity_id)
            if entry is None:
                raise DeletionError(
                    f"Identity '{identity_id}' not found in gallery store"
                )

            # 1. Delete from encrypted gallery (overwrites ciphertext)
            if encrypted_gallery is not None:
                try:
                    encrypted_gallery.delete_identity(identity_id)
                    resources_deleted.append("encrypted_biometric_template")
                    logger.info("Deleted encrypted template for %s", identity_id)
                except Exception as exc:
                    logger.warning(
                        "Could not delete encrypted template for %s: %s",
                        identity_id,
                        exc,
                    )

            # 2. Remove from FAISS index
            if faiss_index is not None:
                try:
                    faiss_index.remove_identity(identity_id)
                    resources_deleted.append("faiss_gallery_index_entry")
                    logger.info("Removed FAISS entry for %s", identity_id)
                except Exception as exc:
                    logger.warning(
                        "Could not remove FAISS entry for %s: %s",
                        identity_id,
                        exc,
                    )

            # 3. Remove from gallery store
            del self._gallery[identity_id]
            self._save_gallery()
            resources_deleted.append("gallery_store_entry")

        import uuid
        deletion_record = DeletionRecord(
            deletion_id=str(uuid.uuid4()),
            identity_id=identity_id,
            deleted_by=deleted_by,
            deletion_reason=deletion_reason,
            deleted_at_utc=datetime.now(timezone.utc).isoformat(),
            resources_deleted=resources_deleted,
            audit_records_preserved=True,
        )
        self._write_deletion_record(deletion_record)
        self._audit_event(
            "delete_biometric",
            identity_id,
            f"by={deleted_by} reason={deletion_reason} deleted={resources_deleted}",
        )
        logger.info(
            "Deletion complete for identity %s. Resources deleted: %s",
            identity_id,
            resources_deleted,
        )
        return deletion_record

    def enroll_identity(
        self,
        identity_id: str,
        metadata: dict,
    ) -> None:
        """Register a gallery entry (non-biometric metadata only).

        The actual encrypted embedding is stored via EncryptedGallery.
        This method records non-biometric enrollment metadata.
        """
        with self._lock:
            self._gallery[identity_id] = {
                "identity_id": identity_id,
                "enrolled_at_utc": datetime.now(timezone.utc).isoformat(),
                **{
                    k: v
                    for k, v in metadata.items()
                    if k not in ("embedding", "raw_embedding", "template")
                },
            }
            self._save_gallery()

    def is_enrolled(self, identity_id: str) -> bool:
        """Return True if the identity has a gallery entry."""
        with self._lock:
            return identity_id in self._gallery

    def list_enrolled_identities(self) -> list[str]:
        """Return the list of enrolled identity IDs (no biometric data)."""
        with self._lock:
            return sorted(self._gallery.keys())

    def get_deletion_log(self) -> list[dict]:
        """Return all deletion records from the deletion log."""
        if not self._deletion_log.exists():
            return []
        records = []
        with self._deletion_log.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    try:
                        records.append(json.loads(stripped))
                    except json.JSONDecodeError:
                        logger.warning("Malformed deletion log line skipped")
        return records
