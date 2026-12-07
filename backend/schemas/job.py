"""Pydantic schemas for async background analysis jobs, incident detail, status updates, and assistant chat."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.schemas.incident import IncidentAnalysisResponse
from backend.schemas.rag import Citation

JobStatus = Literal["queued", "running", "completed", "failed"]
IncidentStatus = Literal["open", "analyzing", "analyzed", "awaiting_approval", "resolved", "action_rejected", "closed"]


class JobCreatedResponse(BaseModel):
    """Returned immediately (202 Accepted) when submitting an incident for async analysis."""

    job_id: str
    status: JobStatus = "queued"
    created_at: datetime


class JobStatusResponse(BaseModel):
    """Polled via GET /api/v1/jobs/{job_id}."""

    model_config = ConfigDict(from_attributes=True)

    job_id: str
    status: JobStatus
    incident_id: str | None = None
    result: IncidentAnalysisResponse | None = None
    error_message: str | None = None
    created_by: str
    created_at: datetime
    completed_at: datetime | None = None


class IncidentStatusUpdateRequest(BaseModel):
    """Payload for PATCH /api/v1/incidents/{incident_id}/status."""

    status: IncidentStatus


class IncidentDetailResponse(BaseModel):
    """Full incident detail returned by GET /api/v1/incidents/{incident_id}."""

    incident_id: str
    title: str
    description: str
    source: str
    severity: str
    category: str
    status: str
    detected_at: datetime | None = None
    created_at: datetime
    updated_at: datetime
    suspected_root_cause: str | None = None
    confidence_score: float | None = None
    supporting_evidence: list[str] = Field(default_factory=list)
    alternative_causes: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    verification_status: str | None = None
    workflow_trace: list[dict[str, object]] = Field(default_factory=list)
    rag_citations: list[dict[str, object]] = Field(default_factory=list)
    model_name: str | None = None
    approvals: list[dict[str, object]] = Field(default_factory=list)


class AssistantChatRequest(BaseModel):
    """Request payload for POST /api/v1/assistant/chat."""

    message: str = Field(..., min_length=1, max_length=4000)
    incident_id: str | None = None
    top_k: int = Field(default=4, ge=1, le=10)


class AssistantChatResponse(BaseModel):
    """Grounded AI assistant reply combining incident context and RAG citations."""

    answer: str
    retrieved_facts: list[str] = Field(default_factory=list)
    ai_hypotheses: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    insufficient_context: bool = False
    incident_id: str | None = None


class AuditLogResponse(BaseModel):
    """Serialized audit trail record."""

    model_config = ConfigDict(from_attributes=True)

    audit_id: str
    who: str
    what: str
    when: datetime
    outcome: str
    details: str | None = None


class AuditLogListResponse(BaseModel):
    """Paginated audit log records."""

    items: list[AuditLogResponse]
    total: int


class TopHypothesisBanner(BaseModel):
    """Top active hypothesis surfaced in the Command Center AI banner."""

    incident_id: str
    title: str
    category: str
    severity: str
    suspected_root_cause: str
    confidence_score: float
    evidence_count: int


class DashboardMetricsResponse(BaseModel):
    """Real database-computed KPIs and distributions for the Incident Command Center."""

    window: str
    total_incidents: int
    active_incidents: int
    critical_count: int
    high_count: int
    resolved_count: int
    pending_approvals: int
    avg_confidence: float
    avg_analysis_seconds: float
    verified_recommendation_rate: float
    severity_counts: dict[str, int] = Field(default_factory=dict)
    category_counts: dict[str, int] = Field(default_factory=dict)
    status_counts: dict[str, int] = Field(default_factory=dict)
    sources: list[str] = Field(default_factory=list)
    top_hypothesis: TopHypothesisBanner | None = None
