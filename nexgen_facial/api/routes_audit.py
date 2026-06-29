"""Audit API routes for NexGen Facial Engine.

Admin and auditor roles only. Provides filtered query and export of audit logs.
"""
from __future__ import annotations

import logging
import uuid
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from api.schemas import AuditQueryRequest, AuditExportRequest, AuditExportResponse
from compliance.audit_export import load_audit_records, filter_records, run_export
from security.audit_logger import AuditLogger

logger = logging.getLogger(__name__)
router = APIRouter()

_DEFAULT_AUDIT_PATH = "audit_logs/audit.jsonl"


@router.post("/query", response_model=list)
async def query_audit_log(request: Request, body: AuditQueryRequest) -> list[dict[str, Any]]:
    """Query the audit log with optional filters.

    Access: admin, auditor roles only.
    Returns: List of audit records (no biometric data included in records).
    """
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    logger.info("Audit query [%s]: user_id=%s action=%s", request_id, body.user_id, body.action)

    records = load_audit_records(_DEFAULT_AUDIT_PATH)
    from datetime import datetime, timezone

    def _parse_ts(ts_str):
        if not ts_str:
            return None
        try:
            dt = datetime.fromisoformat(ts_str)
            return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt
        except ValueError:
            return None

    filtered = filter_records(
        records,
        user_id=body.user_id,
        action=body.action,
        result=body.result,
        target_id=body.target_id,
        since=_parse_ts(body.since),
        until=_parse_ts(body.until),
    )
    return filtered[: body.limit]


@router.post("/export", response_model=AuditExportResponse)
async def export_audit_log(request: Request, body: AuditExportRequest) -> AuditExportResponse:
    """Export audit log to JSON or CSV file.

    Access: admin, auditor roles only.
    """
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    logger.info("Audit export [%s]: format=%s", request_id, body.output_format)

    result = run_export(
        audit_path=_DEFAULT_AUDIT_PATH,
        output_dir="artifacts/audit_exports",
        user_id=body.user_id,
        action=body.action,
        since=body.since,
        until=body.until,
    )

    if body.output_format == "csv":
        output_path = result["csv_path"]
    else:
        output_path = result["json_path"]

    return AuditExportResponse(
        exported_records=result["exported_records"],
        output_path=output_path,
        format=body.output_format,
    )
