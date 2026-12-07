"""SQLAlchemy ORM models for incidents, analyses, knowledge docs, and approvals."""

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.session import Base


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _new_uuid() -> str:
    return str(uuid.uuid4())


class Incident(Base):
    """Stored IT incident derived from ingested logs."""

    __tablename__ = "incidents"
    __table_args__ = (
        Index("ix_incidents_status_severity", "status", "severity"),
        Index("ix_incidents_created_at", "created_at"),
    )

    incident_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[str] = mapped_column(String(100), nullable=False, default="manual")
    severity: Mapped[str] = mapped_column(String(20), nullable=False, default="medium")
    category: Mapped[str] = mapped_column(String(64), nullable=False, default="unknown")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="analyzed")
    detected_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    analyses: Mapped[list["Analysis"]] = relationship(
        back_populates="incident",
        cascade="all, delete-orphan",
        order_by="Analysis.created_at.desc()",
    )
    approvals: Mapped[list["ActionApproval"]] = relationship(
        back_populates="incident",
        cascade="all, delete-orphan",
        order_by="ActionApproval.created_at.desc()",
    )


class Analysis(Base):
    """Root-cause analysis, verification status, and workflow trace for an incident."""

    __tablename__ = "analyses"

    analysis_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    incident_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("incidents.incident_id", ondelete="CASCADE"), nullable=False, index=True
    )
    suspected_root_cause: Mapped[str] = mapped_column(Text, nullable=False)
    confidence_score: Mapped[float] = mapped_column(Float, nullable=False)
    supporting_evidence: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    alternative_causes: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    recommendations: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    verification_status: Mapped[str] = mapped_column(String(32), nullable=False, default="passed")
    workflow_trace: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    rag_citations: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utc_now)

    incident: Mapped[Incident] = relationship(back_populates="analyses")


class KnowledgeDocument(Base):
    """Ingested troubleshooting document metadata synced with ChromaDB vectors."""

    __tablename__ = "knowledge_documents"

    document_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    document_name: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    document_type: Mapped[str] = mapped_column(String(16), nullable=False)
    upload_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    processing_status: Mapped[str] = mapped_column(String(32), nullable=False, default="indexed")
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


class ActionApproval(Base):
    """Human-in-the-loop approval record for proposed system-changing actions."""

    __tablename__ = "action_approvals"

    action_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    incident_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("incidents.incident_id", ondelete="CASCADE"), nullable=False, index=True
    )
    action_type: Mapped[str] = mapped_column(String(64), nullable=False)
    proposed_action: Mapped[str] = mapped_column(String(200), nullable=False)
    purpose: Mapped[str] = mapped_column(Text, nullable=False)
    command_preview: Mapped[str] = mapped_column(String(300), nullable=False)
    risk_level: Mapped[str] = mapped_column(String(20), nullable=False, default="medium")
    approval_status: Mapped[str] = mapped_column(String(24), nullable=False, default="pending")
    approved_by: Mapped[str | None] = mapped_column(String(100), nullable=True)
    approval_timestamp: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    execution_result: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utc_now)

    incident: Mapped[Incident] = relationship(back_populates="approvals")


class AnalysisJob(Base):
    """Background analysis job state for async POST /incidents/analyze polling."""

    __tablename__ = "analysis_jobs"

    job_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="queued", index=True)
    incident_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    result_payload: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by: Mapped[str] = mapped_column(String(100), nullable=False, default="system")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utc_now)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AuditLog(Base):
    """Immutable security and operational audit trail (approvals, uploads, auth events)."""

    __tablename__ = "audit_log"
    __table_args__ = (
        Index("ix_audit_log_when", "when"),
        Index("ix_audit_log_who_what", "who", "what"),
    )

    audit_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    who: Mapped[str] = mapped_column(String(100), nullable=False)
    what: Mapped[str] = mapped_column(String(100), nullable=False)
    when: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utc_now)
    outcome: Mapped[str] = mapped_column(String(32), nullable=False)
    details: Mapped[str | None] = mapped_column(Text, nullable=True)
