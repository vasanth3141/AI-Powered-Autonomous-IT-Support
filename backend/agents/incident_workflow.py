"""9-node LangGraph incident analysis workflow with verification retry and human approval gate."""

import logging
import time
from datetime import datetime
from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from sqlalchemy.orm import Session

from backend.database.models import ActionApproval, Analysis, Incident
from backend.llm.base import LLMProvider, LLMUsage
from backend.llm.prompts import build_recommendations_prompt, build_verification_prompt
from backend.rag.rag_engine import RAGEngine
from backend.schemas.incident import (
    AnalysisPayload,
    AnalyzeIncidentRequest,
    ClassificationResult,
    LogIntelligenceReport,
    ParsedLogEntry,
)
from backend.schemas.rag import Citation, KnowledgeSearchHit
from backend.schemas.workflow import (
    ActionApprovalResponse,
    RecommendationOutput,
    VerificationResult,
    WorkflowTraceStep,
)
from backend.services.classifier import HybridLogClassifier
from backend.services.log_intelligence import LogIntelligenceEngine
from backend.services.rca_service import RootCauseAnalyzer

logger = logging.getLogger(__name__)


class IncidentWorkflowState(TypedDict, total=False):
    """Typed state flowing through the 9 LangGraph incident analysis nodes."""

    raw_logs: str
    title: str | None
    source: str
    sanitized_logs: str
    redacted_logs: str
    report: LogIntelligenceReport
    classification: ClassificationResult
    needs_more_info: bool
    analysis_payload: AnalysisPayload
    rag_hits: list[KnowledgeSearchHit]
    rag_citations: list[Citation]
    recommendation_output: RecommendationOutput
    verification: VerificationResult
    verification_retries: int
    verification_flagged: bool
    approval_required: bool
    human_decision: str | None
    incident_id: str
    created_at: datetime
    pending_actions: list[ActionApprovalResponse]
    total_usage: LLMUsage
    trace: list[WorkflowTraceStep]
    error: str | None


def _merge_usage(current: LLMUsage | None, delta: LLMUsage, fallback_model: str) -> LLMUsage:
    if current is None:
        return delta
    return LLMUsage(
        model_name=delta.model_name or fallback_model,
        prompt_tokens=current.prompt_tokens + delta.prompt_tokens,
        completion_tokens=current.completion_tokens + delta.completion_tokens,
        total_tokens=current.total_tokens + delta.total_tokens,
        latency_ms=round(current.latency_ms + delta.latency_ms, 2),
        attempts=current.attempts + delta.attempts,
        repaired=current.repaired or delta.repaired,
    )


def _append_trace(
    state: IncidentWorkflowState,
    *,
    node: str,
    status: str,
    uses_llm: bool,
    start_ts: float,
    summary: str,
) -> list[WorkflowTraceStep]:
    elapsed = round((time.perf_counter() - start_ts) * 1000.0, 2)
    existing = list(state.get("trace") or [])
    existing.append(
        WorkflowTraceStep(
            node=node,
            status=status,  # type: ignore[arg-type]
            uses_llm=uses_llm,
            duration_ms=elapsed,
            summary=summary,
        )
    )
    return existing


def _derive_title(title_opt: str | None, entries: list[ParsedLogEntry], category: str, raw: str) -> str:
    if title_opt and title_opt.strip():
        return title_opt.strip()[:200]
    for entry in entries:
        if entry.level in {"CRITICAL", "ERROR"}:
            return f"[{category}] {entry.message[:140]}"
    first_msg = entries[0].message[:140] if entries else raw.strip()[:140]
    return f"[{category}] {first_msg}"


def _select_detected_at(entries: list[ParsedLogEntry]) -> datetime | None:
    for entry in entries:
        if entry.timestamp is not None:
            return entry.timestamp
    return None


class IncidentWorkflowRunner:
    """Builds and runs the 9-node LangGraph state machine for IT incident RCA."""

    def __init__(
        self,
        *,
        db: Session,
        llm_provider: LLMProvider,
        rag_engine: RAGEngine | None = None,
        use_langgraph_interrupt: bool = False,
    ) -> None:
        self._db = db
        self._llm = llm_provider
        self._rag = rag_engine
        self._use_interrupt = use_langgraph_interrupt
        self._checkpointer = MemorySaver() if use_langgraph_interrupt else None
        self._graph = self._compile_graph()

    def _compile_graph(self):
        builder = StateGraph(IncidentWorkflowState)

        builder.add_node("validate_input", self._node_validate_input)
        builder.add_node("parse_and_redact", self._node_parse_and_redact)
        builder.add_node("classify_error", self._node_classify_error)
        builder.add_node("root_cause_analysis", self._node_root_cause_analysis)
        builder.add_node("retrieve_knowledge", self._node_retrieve_knowledge)
        builder.add_node("recommend_solutions", self._node_recommend_solutions)
        builder.add_node("verify", self._node_verify)
        builder.add_node("human_approval_gate", self._node_human_approval_gate)
        builder.add_node("persist_and_report", self._node_persist_and_report)

        builder.add_edge(START, "validate_input")
        builder.add_edge("validate_input", "parse_and_redact")
        builder.add_edge("parse_and_redact", "classify_error")
        builder.add_edge("classify_error", "root_cause_analysis")
        builder.add_edge("root_cause_analysis", "retrieve_knowledge")
        builder.add_edge("retrieve_knowledge", "recommend_solutions")
        builder.add_edge("recommend_solutions", "verify")
        builder.add_conditional_edges(
            "verify",
            self._route_after_verify,
            {
                "retry": "recommend_solutions",
                "proceed": "human_approval_gate",
            },
        )
        builder.add_edge("human_approval_gate", "persist_and_report")
        builder.add_edge("persist_and_report", END)

        return builder.compile(checkpointer=self._checkpointer)

    def _node_validate_input(self, state: IncidentWorkflowState) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw = (state.get("raw_logs") or "").replace("\x00", "").strip()
        if not raw:
            raise ValueError("Log payload is empty after sanitization.")
        if len(raw) > 200_000:
            raw = raw[:200_000]
        return {
            "sanitized_logs": raw,
            "verification_retries": 0,
            "verification_flagged": False,
            "trace": _append_trace(
                state,
                node="validate_input",
                status="done",
                uses_llm=False,
                start_ts=t0,
                summary=f"Validated {len(raw)} chars of log input.",
            ),
        }

    def _node_parse_and_redact(self, state: IncidentWorkflowState) -> dict[str, Any]:
        t0 = time.perf_counter()
        hybrid_cls = HybridLogClassifier(llm_provider=None)  # Rules run here; hybrid LLM in Node 3
        engine = LogIntelligenceEngine(classifier=hybrid_cls)
        redacted, report = engine.process(
            state["sanitized_logs"],
            source=state.get("source", "manual"),
        )
        return {
            "redacted_logs": redacted,
            "report": report,
            "trace": _append_trace(
                state,
                node="parse_and_redact",
                status="done",
                uses_llm=False,
                start_ts=t0,
                summary=(
                    f"parser={report.parser_used}, entries={report.total_entries}, "
                    f"redacted={report.redaction_count}, dupes={report.duplicate_count}"
                ),
            ),
        }

    def _node_classify_error(self, state: IncidentWorkflowState) -> dict[str, Any]:
        t0 = time.perf_counter()
        report = state["report"]
        hybrid = HybridLogClassifier(llm_provider=self._llm)
        classification = hybrid.classify(report.entries, raw_logs=state["redacted_logs"])
        updated_report = report.model_copy(update={"classification": classification})
        needs_more = classification.confidence < 0.55 and classification.category == "unknown"
        return {
            "report": updated_report,
            "classification": classification,
            "needs_more_info": needs_more,
            "trace": _append_trace(
                state,
                node="classify_error",
                status="flagged" if needs_more else "done",
                uses_llm=(classification.method == "hybrid_llm"),
                start_ts=t0,
                summary=(
                    f"category={classification.category}, severity={classification.severity}, "
                    f"method={classification.method}, conf={classification.confidence:.2f}"
                ),
            ),
        }

    def _node_root_cause_analysis(self, state: IncidentWorkflowState) -> dict[str, Any]:
        t0 = time.perf_counter()
        analyzer = RootCauseAnalyzer()
        payload, usage = analyzer.analyze(
            redacted_logs=state["redacted_logs"],
            report=state["report"],
            llm_provider=self._llm,
        )
        merged = _merge_usage(state.get("total_usage"), usage, self._llm.model_name)
        return {
            "analysis_payload": payload,
            "total_usage": merged,
            "trace": _append_trace(
                state,
                node="root_cause_analysis",
                status="done",
                uses_llm=True,
                start_ts=t0,
                summary=f"Generated {len(payload.ranked_hypotheses)} ranked hypotheses (conf={payload.confidence_score:.2f}).",
            ),
        }

    def _node_retrieve_knowledge(self, state: IncidentWorkflowState) -> dict[str, Any]:
        t0 = time.perf_counter()
        if self._rag is None:
            return {
                "rag_hits": [],
                "rag_citations": [],
                "trace": _append_trace(
                    state,
                    node="retrieve_knowledge",
                    status="done",
                    uses_llm=False,
                    start_ts=t0,
                    summary="RAG engine not attached; skipped runbook lookup.",
                ),
            }

        classification = state["classification"]
        analysis = state["analysis_payload"]
        evidence_terms = " ".join(analysis.supporting_evidence[:2])
        query = f"{classification.category.replace('_', ' ')} {analysis.suspected_root_cause} {evidence_terms}".strip()
        hits = self._rag._store.search(query, top_k=4, min_score=0.05)
        citations = [
            Citation(
                chunk_id=h.chunk_id,
                document_name=h.document_name,
                page_or_section=h.page_or_section,
            )
            for h in hits
        ]
        return {
            "rag_hits": hits,
            "rag_citations": citations,
            "trace": _append_trace(
                state,
                node="retrieve_knowledge",
                status="done",
                uses_llm=False,
                start_ts=t0,
                summary=f"Retrieved {len(hits)} relevant runbook chunk(s).",
            ),
        }

    def _node_recommend_solutions(self, state: IncidentWorkflowState) -> dict[str, Any]:
        t0 = time.perf_counter()
        classification = state["classification"]
        analysis = state["analysis_payload"]
        rag_hits = state.get("rag_hits") or []
        prev_verify = state.get("verification")
        retries = int(state.get("verification_retries") or 0)
        is_retry = prev_verify is not None and not prev_verify.passed

        sys_prompt, usr_prompt = build_recommendations_prompt(
            category=classification.category,
            severity=classification.severity,
            rca_summary=analysis.suspected_root_cause,
            evidence=analysis.supporting_evidence,
            rag_hits=rag_hits,
            verification_feedback=prev_verify.issues if is_retry and prev_verify else None,
            response_model=RecommendationOutput,
        )
        rec_out, usage = self._llm.generate_structured_with_usage(
            prompt=usr_prompt,
            response_model=RecommendationOutput,
            system_prompt=sys_prompt,
            category=classification.category,
            evidence=analysis.supporting_evidence,
            rag_hits=rag_hits,
        )
        merged = _merge_usage(state.get("total_usage"), usage, self._llm.model_name)
        updated_analysis = analysis.model_copy(
            update={"recommendations": rec_out.recommendations or analysis.recommendations}
        )
        return {
            "recommendation_output": rec_out,
            "analysis_payload": updated_analysis,
            "total_usage": merged,
            "verification_retries": retries + 1 if is_retry else retries,
            "trace": _append_trace(
                state,
                node="recommend_solutions",
                status="retried" if is_retry else "done",
                uses_llm=True,
                start_ts=t0,
                summary=(
                    f"Produced {len(rec_out.recommendations)} recommendation(s) and "
                    f"{len(rec_out.proposed_actions)} proposed action(s)."
                ),
            ),
        }

    def _node_verify(self, state: IncidentWorkflowState) -> dict[str, Any]:
        t0 = time.perf_counter()
        analysis = state["analysis_payload"]
        rec_out = state["recommendation_output"]
        rag_hits = state.get("rag_hits") or []
        retries = int(state.get("verification_retries") or 0)

        actions_summary = [
            f"{a.action_type}: {a.title} ({a.command_preview})" for a in rec_out.proposed_actions
        ]
        sys_prompt, usr_prompt = build_verification_prompt(
            evidence=analysis.supporting_evidence,
            rag_hits=rag_hits,
            recommendations=rec_out.recommendations,
            proposed_actions_summary=actions_summary,
            response_model=VerificationResult,
        )
        verify_res, usage = self._llm.generate_structured_with_usage(
            prompt=usr_prompt,
            response_model=VerificationResult,
            system_prompt=sys_prompt,
            recommendations=rec_out.recommendations,
            evidence=analysis.supporting_evidence,
        )
        merged = _merge_usage(state.get("total_usage"), usage, self._llm.model_name)
        flagged = (not verify_res.passed) and (retries >= 1)
        return {
            "verification": verify_res,
            "verification_flagged": flagged,
            "total_usage": merged,
            "trace": _append_trace(
                state,
                node="verify",
                status="done" if verify_res.passed else ("flagged" if flagged else "retried"),
                uses_llm=True,
                start_ts=t0,
                summary=verify_res.summary,
            ),
        }

    def _route_after_verify(self, state: IncidentWorkflowState) -> str:
        verify_res = state["verification"]
        retries = int(state.get("verification_retries") or 0)
        if not verify_res.passed and retries < 1:
            return "retry"
        return "proceed"

    def _node_human_approval_gate(self, state: IncidentWorkflowState) -> dict[str, Any]:
        t0 = time.perf_counter()
        rec_out = state["recommendation_output"]
        needs_approval = any(action.requires_approval for action in rec_out.proposed_actions)

        decision: str | None = None
        if needs_approval and self._use_interrupt:
            decision = str(
                interrupt(
                    {
                        "message": "Human approval required for proposed system actions.",
                        "proposed_actions": [a.model_dump() for a in rec_out.proposed_actions],
                    }
                )
            )

        return {
            "approval_required": needs_approval,
            "human_decision": decision,
            "trace": _append_trace(
                state,
                node="human_approval_gate",
                status="waiting_approval" if needs_approval else "done",
                uses_llm=False,
                start_ts=t0,
                summary=(
                    f"{len(rec_out.proposed_actions)} action(s) queued for human approval."
                    if needs_approval
                    else "No system-changing actions proposed."
                ),
            ),
        }

    def _node_persist_and_report(self, state: IncidentWorkflowState) -> dict[str, Any]:
        t0 = time.perf_counter()
        report = state["report"]
        classification = state["classification"]
        analysis_payload = state["analysis_payload"]
        rec_out = state["recommendation_output"]
        verify_res = state["verification"]
        flagged = bool(state.get("verification_flagged"))
        approval_required = bool(state.get("approval_required"))
        rag_citations = [c.model_dump() for c in (state.get("rag_citations") or [])]

        # Append final node trace entry before serializing trace to DB
        final_trace = _append_trace(
            state,
            node="persist_and_report",
            status="done",
            uses_llm=False,
            start_ts=t0,
            summary="Persisted incident, analysis, verification trace, and pending approvals.",
        )

        incident_status = "awaiting_approval" if approval_required else "analyzed"
        verification_status = (
            "passed" if verify_res.passed else ("flagged" if flagged else "failed")
        )

        incident = Incident(
            title=_derive_title(
                state.get("title"), report.entries, classification.category, state["redacted_logs"]
            ),
            description=state["redacted_logs"][:10_000],
            source=state.get("source", "manual"),
            severity=classification.severity,
            category=classification.category,
            status=incident_status,
            detected_at=_select_detected_at(report.entries),
        )
        analysis = Analysis(
            incident=incident,
            suspected_root_cause=analysis_payload.suspected_root_cause,
            confidence_score=analysis_payload.confidence_score,
            supporting_evidence=analysis_payload.supporting_evidence,
            alternative_causes=analysis_payload.alternative_causes,
            recommendations=analysis_payload.recommendations,
            verification_status=verification_status,
            workflow_trace=[step.model_dump() for step in final_trace],
            rag_citations=rag_citations,
            model_name=self._llm.model_name,
        )

        approval_rows: list[ActionApproval] = []
        for act in rec_out.proposed_actions:
            approval_rows.append(
                ActionApproval(
                    incident=incident,
                    action_type=act.action_type,
                    proposed_action=act.title,
                    purpose=act.purpose,
                    command_preview=act.command_preview,
                    risk_level=act.risk_level,
                    approval_status="pending",
                )
            )

        try:
            self._db.add(incident)
            self._db.add(analysis)
            for row in approval_rows:
                self._db.add(row)
            self._db.commit()
            self._db.refresh(incident)
            for row in approval_rows:
                self._db.refresh(row)
        except Exception:
            self._db.rollback()
            logger.exception("Failed to persist workflow output")
            raise

        return {
            "incident_id": incident.incident_id,
            "created_at": incident.created_at,
            "pending_actions": [ActionApprovalResponse.model_validate(r) for r in approval_rows],
            "trace": final_trace,
        }

    def run(self, request: AnalyzeIncidentRequest, thread_id: str = "default") -> IncidentWorkflowState:
        """Execute the LangGraph workflow from raw request to persisted report."""
        initial: IncidentWorkflowState = {
            "raw_logs": request.raw_logs,
            "title": request.title,
            "source": request.source,
        }
        config = {"configurable": {"thread_id": thread_id}} if self._checkpointer else None
        return self._graph.invoke(initial, config=config)
