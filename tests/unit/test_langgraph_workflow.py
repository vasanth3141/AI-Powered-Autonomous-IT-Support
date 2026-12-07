"""Unit tests for the 9-node LangGraph workflow, verification retry loop, interrupt, and allowlist."""

from pathlib import Path

import pytest
from sqlalchemy.orm import Session, sessionmaker

from backend.agents.incident_workflow import IncidentWorkflowRunner
from backend.database.models import ActionApproval
from backend.database.session import build_engine, init_db
from backend.llm.base import LLMProvider, LLMUsage
from backend.llm.mock_provider import MockLLMProvider
from backend.rag.embeddings import DeterministicMockEmbedder
from backend.rag.rag_engine import RAGEngine
from backend.rag.vector_store import ChromaVectorStore
from backend.schemas.incident import AnalyzeIncidentRequest
from backend.schemas.workflow import VerificationResult
from backend.services.approval_service import (
    ApprovalError,
    approve_action,
    reject_action,
)


class _VerificationFailLLM(LLMProvider):
    """LLM stub where verification fails once (or always) to test conditional retry routing."""

    def __init__(self, fail_times: int = 1) -> None:
        self._fail_times = fail_times
        self._verify_calls = 0
        self._mock = MockLLMProvider()

    @property
    def model_name(self) -> str:
        return "verify-test-llm"

    def generate_structured_with_usage(self, prompt, response_model, system_prompt=None, **context):
        if response_model is VerificationResult:
            self._verify_calls += 1
            if self._verify_calls <= self._fail_times:
                res = VerificationResult(
                    passed=False,
                    unsupported_claims=["Unsupported restart claim"],
                    issues=["Cite observed log line before recommending restart"],
                    summary=f"Verification failed on attempt {self._verify_calls}.",
                )
                return res, LLMUsage(model_name=self.model_name)
        return self._mock.generate_structured_with_usage(
            prompt, response_model, system_prompt=system_prompt, **context
        )


def _setup_deps(tmp_path: Path) -> tuple[Session, RAGEngine]:
    db_file = tmp_path / "wf.db"
    engine = build_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(engine)
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, class_=Session)
    db = SessionLocal()
    store = ChromaVectorStore(
        persist_dir=str(tmp_path / "chroma_wf"),
        embedder=DeterministicMockEmbedder(),
    )
    rag = RAGEngine(vector_store=store)
    rag.ingest_document(
        db=db,
        filename="mysql_runbook.md",
        content=b"# MySQL\nVerify port 3306 connectivity and check error logs.",
    )
    return db, rag


def test_workflow_executes_all_9_nodes_and_persists_approvals(tmp_path: Path) -> None:
    db, rag = _setup_deps(tmp_path)
    try:
        runner = IncidentWorkflowRunner(
            db=db,
            llm_provider=MockLLMProvider(),
            rag_engine=rag,
        )
        state = runner.run(
            AnalyzeIncidentRequest(
                raw_logs="2026-12-07 10:14:22 ERROR [orders] Can't connect to MySQL server on '10.0.2.15:3306'",
                source="orders",
            )
        )
        node_names = [step.node for step in state["trace"]]
        assert node_names == [
            "validate_input",
            "parse_and_redact",
            "classify_error",
            "root_cause_analysis",
            "retrieve_knowledge",
            "recommend_solutions",
            "verify",
            "human_approval_gate",
            "persist_and_report",
        ]
        assert state["approval_required"] is True
        assert len(state["pending_actions"]) == 1
        assert len(state["rag_citations"]) >= 1
    finally:
        db.close()


def test_workflow_retries_recommend_once_when_verify_fails(tmp_path: Path) -> None:
    db, rag = _setup_deps(tmp_path)
    try:
        runner = IncidentWorkflowRunner(
            db=db,
            llm_provider=_VerificationFailLLM(fail_times=1),
            rag_engine=rag,
        )
        state = runner.run(
            AnalyzeIncidentRequest(
                raw_logs="2026-12-07 10:18:01 ERROR [gw] POST /checkout returned 500 Internal Server Error",
                source="gw",
            )
        )
        node_names = [step.node for step in state["trace"]]
        assert node_names.count("recommend_solutions") == 2
        assert node_names.count("verify") == 2
        assert state["verification"].passed is True
        assert state["verification_flagged"] is False
    finally:
        db.close()


def test_workflow_flags_when_verification_fails_after_retry(tmp_path: Path) -> None:
    db, rag = _setup_deps(tmp_path)
    try:
        runner = IncidentWorkflowRunner(
            db=db,
            llm_provider=_VerificationFailLLM(fail_times=5),
            rag_engine=rag,
        )
        state = runner.run(
            AnalyzeIncidentRequest(
                raw_logs="2026-12-07 10:18:01 ERROR [gw] POST /checkout returned 500 Internal Server Error",
                source="gw",
            )
        )
        assert state["verification"].passed is False
        assert state["verification_flagged"] is True
        assert state["verification_retries"] == 1
    finally:
        db.close()


def test_workflow_langgraph_interrupt_pauses_at_human_approval_gate(tmp_path: Path) -> None:
    db, rag = _setup_deps(tmp_path)
    try:
        runner = IncidentWorkflowRunner(
            db=db,
            llm_provider=MockLLMProvider(),
            rag_engine=rag,
            use_langgraph_interrupt=True,
        )
        paused_state = runner.run(
            AnalyzeIncidentRequest(
                raw_logs="2026-12-07 10:14:22 ERROR [orders] Can't connect to MySQL server on '10.0.2.15:3306'",
                source="orders",
            ),
            thread_id="thread-pause-test",
        )
        assert "__interrupt__" in paused_state
        assert "incident_id" not in paused_state
    finally:
        db.close()


def test_approval_service_enforces_allowlist_and_transitions(tmp_path: Path) -> None:
    db, rag = _setup_deps(tmp_path)
    try:
        runner = IncidentWorkflowRunner(db=db, llm_provider=MockLLMProvider(), rag_engine=rag)
        state = runner.run(
            AnalyzeIncidentRequest(
                raw_logs="2026-12-07 10:14:22 ERROR [orders] Can't connect to MySQL server on '10.0.2.15:3306'",
                source="orders",
            )
        )
        action_id = state["pending_actions"][0].action_id

        approved = approve_action(db, action_id=action_id, actor="sre-lead", comment="Safe probe OK")
        assert approved.approval_status == "approved"
        assert "SIMULATED" in (approved.execution_result or "")

        # Double approve/reject must fail
        with pytest.raises(ApprovalError):
            reject_action(db, action_id=action_id, actor="sre-lead")

        # Non-allowlisted action_type cannot be executed
        rogue = ActionApproval(
            incident_id=state["incident_id"],
            action_type="arbitrary_shell_exec",
            proposed_action="Run rm -rf",
            purpose="Malicious test",
            command_preview="rm -rf /",
            risk_level="high",
            approval_status="pending",
        )
        db.add(rogue)
        db.commit()
        with pytest.raises(ApprovalError):
            approve_action(db, action_id=rogue.action_id, actor="sre-lead")
    finally:
        db.close()
