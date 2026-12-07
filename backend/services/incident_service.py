"""Incident analysis orchestration, filtering, detail, and status services."""

from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from backend.agents.incident_workflow import IncidentWorkflowRunner
from backend.database.models import Incident
from backend.llm.base import LLMProvider
from backend.rag.rag_engine import RAGEngine
from backend.schemas.incident import (
    AnalyzeIncidentRequest,
    IncidentAnalysisResponse,
    IncidentListResponse,
    IncidentSummary,
)
from backend.schemas.job import IncidentDetailResponse
from backend.schemas.workflow import ActionApprovalResponse


def analyze_and_store_incident(
    request: AnalyzeIncidentRequest,
    db: Session,
    llm_provider: LLMProvider,
    rag_engine: RAGEngine | None = None,
) -> IncidentAnalysisResponse:
    """Execute the 9-node LangGraph workflow and return the persisted report."""
    runner = IncidentWorkflowRunner(
        db=db,
        llm_provider=llm_provider,
        rag_engine=rag_engine,
        use_langgraph_interrupt=False,
    )
    final_state = runner.run(request)
    report = final_state["report"]
    classification = final_state["classification"]
    verify_res = final_state["verification"]
    flagged = bool(final_state.get("verification_flagged"))
    verification_status = (
        "passed" if verify_res.passed else ("flagged" if flagged else "failed")
    )
    approval_required = bool(final_state.get("approval_required"))

    return IncidentAnalysisResponse(
        incident_id=final_state["incident_id"],
        title=(
            request.title.strip()[:200]
            if request.title and request.title.strip()
            else f"[{classification.category}] {report.entries[0].message[:140] if report.entries else 'Incident'}"
        ),
        source=request.source,
        severity=classification.severity,
        category=classification.category,
        classification_method=classification.method,
        status="awaiting_approval" if approval_required else "analyzed",
        parsed_count=report.total_entries,
        unique_count=report.unique_entries,
        duplicate_count=report.duplicate_count,
        redaction_count=report.redaction_count,
        parser_used=report.parser_used,
        top_patterns=report.top_patterns,
        groups=report.groups,
        classification_confidence=classification.confidence,
        analysis=final_state["analysis_payload"],
        verification_status=verification_status,
        verification_flagged=flagged,
        rag_citations=final_state.get("rag_citations") or [],
        pending_actions=final_state.get("pending_actions") or [],
        workflow_trace=final_state.get("trace") or [],
        model_name=llm_provider.model_name,
        llm_usage=final_state.get("total_usage"),
        created_at=final_state["created_at"],
    )


def list_incidents(
    db: Session,
    *,
    limit: int = 20,
    offset: int = 0,
    status_filter: str | None = None,
    severity: str | None = None,
    category: str | None = None,
    source: str | None = None,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
) -> IncidentListResponse:
    """Return paginated and filtered incidents ordered newest-first alongside total count."""
    filters = []
    if status_filter:
        filters.append(Incident.status == status_filter)
    if severity:
        filters.append(Incident.severity == severity)
    if category:
        filters.append(Incident.category == category)
    if source:
        filters.append(Incident.source == source)
    if start_date:
        filters.append(Incident.created_at >= start_date)
    if end_date:
        filters.append(Incident.created_at <= end_date)

    count_stmt = select(func.count()).select_from(Incident)
    rows_stmt = (
        select(Incident)
        .options(selectinload(Incident.analyses))
        .order_by(Incident.created_at.desc())
        .offset(offset)
        .limit(limit)
    )
    for condition in filters:
        count_stmt = count_stmt.where(condition)
        rows_stmt = rows_stmt.where(condition)

    total = db.scalar(count_stmt) or 0
    rows = db.scalars(rows_stmt).all()

    items: list[IncidentSummary] = []
    for row in rows:
        latest_analysis = row.analyses[0] if row.analyses else None
        items.append(
            IncidentSummary(
                incident_id=row.incident_id,
                title=row.title,
                source=row.source,
                severity=row.severity,
                category=row.category,
                status=row.status,
                suspected_root_cause=latest_analysis.suspected_root_cause if latest_analysis else None,
                confidence_score=latest_analysis.confidence_score if latest_analysis else None,
                created_at=row.created_at,
            )
        )

    return IncidentListResponse(items=items, total=total)


def get_incident_detail(db: Session, incident_id: str) -> IncidentDetailResponse | None:
    """Return full incident details, analysis, workflow trace, citations, and approvals."""
    incident = db.scalar(
        select(Incident)
        .options(selectinload(Incident.analyses), selectinload(Incident.approvals))
        .where(Incident.incident_id == incident_id)
    )
    if incident is None:
        return None

    latest = incident.analyses[0] if incident.analyses else None
    approvals = [
        ActionApprovalResponse.model_validate(a).model_dump() for a in incident.approvals
    ]

    return IncidentDetailResponse(
        incident_id=incident.incident_id,
        title=incident.title,
        description=incident.description,
        source=incident.source,
        severity=incident.severity,
        category=incident.category,
        status=incident.status,
        detected_at=incident.detected_at,
        created_at=incident.created_at,
        updated_at=incident.updated_at,
        suspected_root_cause=latest.suspected_root_cause if latest else None,
        confidence_score=latest.confidence_score if latest else None,
        supporting_evidence=latest.supporting_evidence if latest else [],
        alternative_causes=latest.alternative_causes if latest else [],
        recommendations=latest.recommendations if latest else [],
        verification_status=latest.verification_status if latest else None,
        workflow_trace=latest.workflow_trace if latest else [],
        rag_citations=latest.rag_citations if latest else [],
        model_name=latest.model_name if latest else None,
        approvals=approvals,
    )


def update_incident_status(
    db: Session, incident_id: str, new_status: str
) -> IncidentSummary | None:
    """Update incident status transactionally and return the updated summary."""
    incident = db.scalar(
        select(Incident)
        .options(selectinload(Incident.analyses))
        .where(Incident.incident_id == incident_id)
    )
    if incident is None:
        return None

    incident.status = new_status
    db.commit()
    db.refresh(incident)
    latest = incident.analyses[0] if incident.analyses else None
    return IncidentSummary(
        incident_id=incident.incident_id,
        title=incident.title,
        source=incident.source,
        severity=incident.severity,
        category=incident.category,
        status=incident.status,
        suspected_root_cause=latest.suspected_root_cause if latest else None,
        confidence_score=latest.confidence_score if latest else None,
        created_at=incident.created_at,
    )
