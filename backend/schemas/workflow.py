"""Pydantic schemas for LangGraph workflow trace, verification, and human approvals."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

AllowlistedActionType = Literal[
    "restart_service",
    "check_db_connection",
    "update_config",
    "clear_cache",
]


class ProposedAction(BaseModel):
    """System-changing or diagnostic action proposed by the recommendation node."""

    action_type: AllowlistedActionType
    title: str = Field(..., min_length=1, max_length=200)
    purpose: str = Field(..., min_length=1)
    command_preview: str = Field(..., min_length=1, max_length=300)
    risk_level: Literal["low", "medium", "high"] = "medium"
    risks: list[str] = Field(default_factory=list)
    requires_approval: bool = True


class RecommendationOutput(BaseModel):
    """Structured output of Node 6 (Recommend solutions)."""

    recommendations: list[str] = Field(default_factory=list)
    diagnostic_commands: list[str] = Field(default_factory=list)
    proposed_actions: list[ProposedAction] = Field(default_factory=list)


class VerificationResult(BaseModel):
    """Structured output of Node 7 (Verify recommendations against evidence and RAG)."""

    passed: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    summary: str = Field(..., min_length=1)


class WorkflowTraceStep(BaseModel):
    """Per-node execution trace entry for observability and the Agent Workflow view."""

    node: str
    status: Literal["done", "running", "waiting_approval", "retried", "flagged", "failed"]
    uses_llm: bool
    duration_ms: float = 0.0
    summary: str = ""


class ActionApprovalResponse(BaseModel):
    """Serialized view of an ActionApproval DB row."""

    model_config = ConfigDict(from_attributes=True)

    action_id: str
    incident_id: str
    action_type: str
    proposed_action: str
    purpose: str
    command_preview: str
    risk_level: str
    approval_status: str
    approved_by: str | None = None
    approval_timestamp: datetime | None = None
    execution_result: str | None = None


class ApprovalDecisionRequest(BaseModel):
    """Payload for approving or rejecting a pending action."""

    comment: str | None = Field(default=None, max_length=500)
    actor: str = Field(default="local-approver", min_length=1, max_length=100)
