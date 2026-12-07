"""Persistent audit logging service for authentication, uploads, status changes, and approvals."""

import logging

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.database.models import AuditLog
from backend.schemas.job import AuditLogListResponse, AuditLogResponse

logger = logging.getLogger("audit.db")


def record_audit_event(
    db: Session,
    *,
    who: str,
    what: str,
    outcome: str,
    details: str | None = None,
) -> AuditLogResponse:
    """Persist an audit log entry safely inside the database."""
    entry = AuditLog(
        who=who[:100],
        what=what[:100],
        outcome=outcome[:32],
        details=details[:2000] if details else None,
    )
    try:
        db.add(entry)
        db.commit()
        db.refresh(entry)
    except Exception:
        db.rollback()
        logger.exception("Failed to write AuditLog row who=%s what=%s", who, what)
        raise
    return AuditLogResponse.model_validate(entry)


def list_audit_logs(
    db: Session,
    *,
    limit: int = 50,
    offset: int = 0,
    who: str | None = None,
    what: str | None = None,
) -> AuditLogListResponse:
    """Query audit log records ordered newest-first with optional filters."""
    filters = []
    if who:
        filters.append(AuditLog.who == who)
    if what:
        filters.append(AuditLog.what == what)

    count_stmt = select(func.count()).select_from(AuditLog)
    rows_stmt = select(AuditLog).order_by(AuditLog.when.desc()).offset(offset).limit(limit)
    for cond in filters:
        count_stmt = count_stmt.where(cond)
        rows_stmt = rows_stmt.where(cond)

    total = db.scalar(count_stmt) or 0
    rows = db.scalars(rows_stmt).all()
    return AuditLogListResponse(
        items=[AuditLogResponse.model_validate(r) for r in rows],
        total=total,
    )
