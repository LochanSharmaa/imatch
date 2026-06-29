"""Audit log export for NexGen Facial Engine.

Provides filtered export of audit logs to CSV and JSON formats.
Access is restricted to admin and auditor roles.
"""
from __future__ import annotations

import csv
import io
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_DEFAULT_AUDIT_PATH: str = "audit_logs/audit.jsonl"


def _parse_timestamp(ts: str) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp string into a datetime object."""
    try:
        dt = datetime.fromisoformat(ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except (ValueError, TypeError):
        return None


def load_audit_records(
    audit_path: str | Path = _DEFAULT_AUDIT_PATH,
) -> list[dict]:
    """Load all records from a JSONL audit log file.

    Args:
        audit_path: Path to the .jsonl audit log file.

    Returns:
        List of audit record dicts.
    """
    path = Path(audit_path)
    if not path.exists():
        logger.warning("Audit log not found: %s", path)
        return []
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                logger.warning("Line %d: malformed JSON in audit log: %s", line_no, exc)
    return records


def filter_records(
    records: list[dict],
    user_id: Optional[str] = None,
    action: Optional[str] = None,
    result: Optional[str] = None,
    target_id: Optional[str] = None,
    since: Optional[datetime] = None,
    until: Optional[datetime] = None,
) -> list[dict]:
    """Filter audit records by optional criteria.

    Args:
        records:   Full list of audit records.
        user_id:   Filter by exact user_id.
        action:    Filter by action substring match.
        result:    Filter by exact result string.
        target_id: Filter by exact target_id.
        since:     Include records at or after this datetime.
        until:     Include records before or at this datetime.

    Returns:
        Filtered list of records.
    """
    filtered: list[dict] = []
    for rec in records:
        if user_id is not None and rec.get("user_id") != user_id:
            continue
        if action is not None and action.lower() not in str(rec.get("action", "")).lower():
            continue
        if result is not None and rec.get("result") != result:
            continue
        if target_id is not None and rec.get("target_id") != target_id:
            continue
        ts_str = rec.get("timestamp", "")
        if since is not None or until is not None:
            ts = _parse_timestamp(ts_str)
            if ts is None:
                continue
            if since is not None and ts < since:
                continue
            if until is not None and ts > until:
                continue
        filtered.append(rec)
    return filtered


def export_to_json(
    records: list[dict],
    output_path: str | Path,
    indent: int = 2,
) -> int:
    """Export records to a JSON file.

    Args:
        records:     List of audit record dicts.
        output_path: Destination file path.
        indent:      JSON indentation level.

    Returns:
        Number of records written.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(records, indent=indent, default=str),
        encoding="utf-8",
    )
    logger.info("Exported %d audit records to JSON: %s", len(records), path)
    return len(records)


def export_to_csv(
    records: list[dict],
    output_path: str | Path,
) -> int:
    """Export records to a CSV file.

    Args:
        records:     List of audit record dicts.
        output_path: Destination file path.

    Returns:
        Number of records written.
    """
    if not records:
        logger.warning("No records to export to CSV")
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
        return 0

    # Collect all field names (preserving order: timestamp first)
    priority_fields = ["timestamp", "request_id", "user_id", "action", "target_id", "result", "reason"]
    all_keys: list[str] = list(priority_fields)
    for rec in records:
        for k in rec.keys():
            if k not in all_keys:
                all_keys.append(k)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=all_keys, extrasaction="ignore")
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec.get(k, "") for k in all_keys})
    logger.info("Exported %d audit records to CSV: %s", len(records), path)
    return len(records)


def run_export(
    audit_path: str | Path = _DEFAULT_AUDIT_PATH,
    output_dir: str | Path = "artifacts/audit_exports",
    user_id: Optional[str] = None,
    action: Optional[str] = None,
    result: Optional[str] = None,
    target_id: Optional[str] = None,
    since: Optional[str] = None,
    until: Optional[str] = None,
) -> dict:
    """Run a full filtered export to both JSON and CSV.

    Args:
        audit_path: Source audit JSONL file.
        output_dir: Directory to write output files.
        user_id, action, result, target_id: Filter parameters.
        since, until: ISO-8601 datetime strings for time range filtering.

    Returns:
        Dict with file paths and record count.
    """
    since_dt = _parse_timestamp(since) if since else None
    until_dt = _parse_timestamp(until) if until else None

    records = load_audit_records(audit_path)
    filtered = filter_records(
        records,
        user_id=user_id,
        action=action,
        result=result,
        target_id=target_id,
        since=since_dt,
        until=until_dt,
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    timestamp_slug = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    json_path = out / f"audit_export_{timestamp_slug}.json"
    csv_path = out / f"audit_export_{timestamp_slug}.csv"

    export_to_json(filtered, json_path)
    export_to_csv(filtered, csv_path)

    return {
        "total_source_records": len(records),
        "exported_records": len(filtered),
        "json_path": str(json_path),
        "csv_path": str(csv_path),
    }
