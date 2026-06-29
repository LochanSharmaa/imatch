"""Append-only tamper-evident audit logger for NexGen Facial Engine.

Every biometric action (enroll, verify, gallery-search, delete, consent-change)
must be recorded here. The hash chain makes individual record tampering detectable.

SECURITY: Do NOT use this module to log raw biometric embeddings.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_GENESIS_HASH: str = "GENESIS"


def _compute_event_hash(body: dict[str, Any], secret: bytes) -> str:
    """Compute HMAC-SHA256 of the canonical JSON body."""
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hmac.new(secret, canonical.encode("utf-8"), hashlib.sha256).hexdigest()


def _hash_ip(ip: str) -> str:
    """One-way hash of IP address for privacy."""
    return hashlib.sha256(ip.encode("utf-8")).hexdigest()[:16]


class AuditLogger:
    """Thread-safe append-only JSONL audit log with HMAC hash chain.

    Each event contains:
        timestamp       — ISO-8601 UTC timestamp
        request_id      — UUID for this request
        user_id         — Authenticated principal ID
        action          — Action name (e.g. enroll_identity, verify_identity)
        target_id       — Identity or resource being acted upon (optional)
        result          — "success" | "denied" | "error" | "review_required"
        reason          — Operator-provided lawful-use reason
        ip_hash         — Truncated SHA-256 of client IP
        previous_hash   — Event hash of the preceding record (chain link)
        event_hash      — HMAC-SHA256 of this record
    """

    def __init__(
        self,
        path: str | Path = "audit_logs/audit.jsonl",
        secret: str = "local-dev-secret-change-in-production",
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._secret_bytes: bytes = secret.encode("utf-8")
        self._lock = threading.Lock()

    def _get_previous_hash(self) -> str:
        """Read the event_hash of the last record, or GENESIS if empty."""
        if not self.path.exists() or self.path.stat().st_size == 0:
            return _GENESIS_HASH
        try:
            with self.path.open("rb") as fh:
                # Seek backward to find last non-empty line efficiently
                fh.seek(0, 2)
                file_size = fh.tell()
                pos = file_size - 1
                lines: list[bytes] = []
                buf = b""
                while pos >= 0:
                    fh.seek(pos)
                    ch = fh.read(1)
                    if ch == b"\n" and buf.strip():
                        lines.append(buf[::-1])
                        break
                    buf += ch
                    pos -= 1
                if not lines and buf.strip():
                    lines.append(buf[::-1])
                if not lines:
                    return _GENESIS_HASH
                last_line = lines[0].decode("utf-8", errors="replace").strip()
                record = json.loads(last_line)
                return str(record.get("event_hash", _GENESIS_HASH))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.warning("Could not read previous hash from audit log: %s", exc)
            return _GENESIS_HASH

    def append(
        self,
        user_id: str,
        action: str,
        result: str,
        reason: str,
        request_id: Optional[str] = None,
        target_id: Optional[str] = None,
        ip: str = "unknown",
        extra: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Append one audit event. Returns the written record.

        Args:
            user_id:    Authenticated principal ID.
            action:     Action name, e.g. "enroll_identity".
            result:     Outcome, e.g. "success", "denied", "error".
            reason:     Lawful-use reason string.
            request_id: Optional request UUID; generated if not provided.
            target_id:  Identity or resource being acted upon.
            ip:         Client IP address (will be hashed, never stored raw).
            extra:      Optional dict of additional non-biometric fields.

        Returns:
            The complete audit record that was written.
        """
        with self._lock:
            previous_hash = self._get_previous_hash()
            body: dict[str, Any] = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "request_id": request_id or str(uuid.uuid4()),
                "user_id": user_id,
                "action": action,
                "target_id": target_id or "",
                "result": result,
                "reason": reason,
                "ip_hash": _hash_ip(ip),
                "previous_hash": previous_hash,
            }
            if extra:
                # Only allow scalar values to prevent embedding leakage
                safe_extra = {
                    k: v
                    for k, v in extra.items()
                    if isinstance(v, (str, int, float, bool, type(None)))
                }
                body.update(safe_extra)
            body["event_hash"] = _compute_event_hash(body, self._secret_bytes)
            line = json.dumps(body, sort_keys=True, separators=(",", ":")) + "\n"
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
            logger.debug("Audit: action=%s result=%s user=%s", action, result, user_id)
            return body

    def export(self) -> list[dict[str, Any]]:
        """Return all records as a list of dicts."""
        if not self.path.exists():
            return []
        records: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    try:
                        records.append(json.loads(stripped))
                    except json.JSONDecodeError:
                        logger.warning("Malformed audit line skipped")
        return records

    def verify_chain(self) -> tuple[bool, list[str]]:
        """Verify the HMAC hash chain for tamper detection.

        Returns:
            (chain_valid, list_of_errors)
        """
        records = self.export()
        errors: list[str] = []
        previous_hash = _GENESIS_HASH
        for idx, record in enumerate(records):
            stored_hash = record.get("event_hash", "")
            # Recompute hash from body minus event_hash
            body = {k: v for k, v in record.items() if k != "event_hash"}
            expected_hash = _compute_event_hash(body, self._secret_bytes)
            if stored_hash != expected_hash:
                errors.append(f"Record {idx}: event_hash mismatch")
            if record.get("previous_hash") != previous_hash:
                errors.append(f"Record {idx}: previous_hash chain broken")
            previous_hash = stored_hash
        return len(errors) == 0, errors
