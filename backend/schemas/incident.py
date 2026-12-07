"""Pydantic schemas for log intelligence, RCA, classification, and API contracts."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.llm.base import LLMUsage
from backend.schemas.rag import Citation
from backend.schemas.workflow import ActionApprovalResponse, WorkflowTraceStep

SeverityLevel = Literal["critical", "high", "medium", "low", "info"]

ALLOWED_CATEGORIES = (
    "database_connection",
    "database_timeout",
    "http_5xx",
    "http_4xx",
    "python_runtime",
    "memory_cpu",
    "auth_failure",
    "network_timeout",
    "server_unavailable",
    "config_error",
    "unknown",
)


class ParsedLogEntry(BaseModel):
    """Normalized representation of a single parsed log entry or multi-line traceback."""

    timestamp: datetime | None = None
    level: str = "INFO"
    message: str
    raw_line: str
    source: str = "manual"
    line_number: int = 1
    parser_name: str = "plain_text"
    is_stack_trace: bool = False
    exception_type: str | None = None
    stack_frames: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RedactionResult(BaseModel):
    """Result of secret and PII redaction over log text."""

    redacted_text: str
    redaction_count: int = 0
    redacted_types: list[str] = Field(default_factory=list)


class LogPatternSummary(BaseModel):
    """Recurring normalized log pattern with frequency count."""

    pattern: str
    count: int
    severity: SeverityLevel
    sample_message: str


class LogGroup(BaseModel):
    """Grouped log entries sharing a normalized error signature and category."""

    group_id: str
    category: str
    severity: SeverityLevel
    signature: str
    count: int
    first_seen: datetime | None = None
    last_seen: datetime | None = None
    sample_lines: list[str] = Field(default_factory=list)


class ClassificationResult(BaseModel):
    """Output of the hybrid/rule-based log classifier."""

    category: str
    severity: SeverityLevel
    confidence: float = Field(ge=0.0, le=1.0)
    rule_matched: str | None = None
    method: Literal["rule", "hybrid_llm", "fallback"] = "rule"
    reasoning: str | None = None


class LLMClassificationOutput(BaseModel):
    """Structured output schema for LLM fallback classification."""

    category: Literal[
        "database_connection",
        "database_timeout",
        "http_5xx",
        "http_4xx",
        "python_runtime",
        "memory_cpu",
        "auth_failure",
        "network_timeout",
        "server_unavailable",
        "config_error",
        "unknown",
    ]
    severity: SeverityLevel
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = Field(..., min_length=1)


class LogIntelligenceReport(BaseModel):
    """Aggregated output from parsing, redaction, dedupe, grouping, and classification."""

    parser_used: str
    total_entries: int
    unique_entries: int
    duplicate_count: int
    redaction_count: int
    redacted_types: list[str] = Field(default_factory=list)
    entries: list[ParsedLogEntry] = Field(default_factory=list)
    top_patterns: list[LogPatternSummary] = Field(default_factory=list)
    groups: list[LogGroup] = Field(default_factory=list)
    classification: ClassificationResult


class RootCauseHypothesis(BaseModel):
    """Single ranked root-cause hypothesis with supporting evidence."""

    rank: int = Field(default=1, ge=1)
    hypothesis: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    evidence: list[str] = Field(default_factory=list)
    status: Literal["hypothesis", "needs_verification"] = "hypothesis"


class AnalysisPayload(BaseModel):
    """Structured root-cause analysis returned by an LLMProvider."""

    suspected_root_cause: str = Field(..., min_length=1)
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    is_confirmed: bool = False
    ranked_hypotheses: list[RootCauseHypothesis] = Field(default_factory=list)
    supporting_evidence: list[str] = Field(default_factory=list)
    alternative_causes: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    verification_steps: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


class AnalyzeIncidentRequest(BaseModel):
    """Request payload for submitting raw logs for analysis."""

    raw_logs: str = Field(..., min_length=1, max_length=200_000)
    title: str | None = Field(default=None, max_length=200)
    source: str = Field(default="manual", min_length=1, max_length=100)


class IncidentAnalysisResponse(BaseModel):
    """Full response returned after analyzing and persisting an incident."""

    model_config = ConfigDict(from_attributes=True)

    incident_id: str
    title: str
    source: str
    severity: SeverityLevel
    category: str
    classification_method: str = "rule"
    status: str
    parsed_count: int
    unique_count: int = 0
    duplicate_count: int = 0
    redaction_count: int = 0
    parser_used: str = "plain_text"
    top_patterns: list[LogPatternSummary] = Field(default_factory=list)
    groups: list[LogGroup] = Field(default_factory=list)
    classification_confidence: float = Field(ge=0.0, le=1.0)
    analysis: AnalysisPayload
    verification_status: str = "passed"
    verification_flagged: bool = False
    rag_citations: list[Citation] = Field(default_factory=list)
    pending_actions: list[ActionApprovalResponse] = Field(default_factory=list)
    workflow_trace: list[WorkflowTraceStep] = Field(default_factory=list)
    model_name: str
    llm_usage: LLMUsage | None = None
    created_at: datetime


class IncidentSummary(BaseModel):
    """Lightweight incident item for list views."""

    model_config = ConfigDict(from_attributes=True)

    incident_id: str
    title: str
    source: str
    severity: str
    category: str
    status: str
    suspected_root_cause: str | None = None
    confidence_score: float | None = None
    created_at: datetime


class IncidentListResponse(BaseModel):
    """Paginated list of incidents."""

    items: list[IncidentSummary]
    total: int


class HealthResponse(BaseModel):
    """API health check payload."""

    status: str
    environment: str
    llm_provider: str
    database: str
