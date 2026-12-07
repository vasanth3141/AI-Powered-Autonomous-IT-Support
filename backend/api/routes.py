"""FastAPI v1 endpoints: Auth/RBAC, Async Jobs, Incidents, Knowledge RAG, Assistant, Approvals."""

import logging
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import StreamingResponse
from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from backend.database.session import get_db, get_session_factory
from backend.llm.base import LLMProvider
from backend.llm.factory import get_llm_provider
from backend.middleware.auth import authenticate_user, create_access_token, require_role
from backend.middleware.rate_limit import limiter
from backend.rag.embeddings import get_embedding_provider
from backend.rag.loader import DocumentValidationError
from backend.rag.rag_engine import RAGEngine
from backend.rag.vector_store import ChromaVectorStore
from backend.schemas.auth import LoginRequest, TokenResponse, UserIdentity
from backend.schemas.incident import (
    AnalyzeIncidentRequest,
    HealthResponse,
    IncidentListResponse,
    IncidentSummary,
)
from backend.schemas.job import (
    AssistantChatRequest,
    AssistantChatResponse,
    AuditLogListResponse,
    DashboardMetricsResponse,
    IncidentDetailResponse,
    IncidentStatusUpdateRequest,
    JobCreatedResponse,
    JobStatusResponse,
)
from backend.schemas.rag import (
    GroundedRAGAnswer,
    KnowledgeDocumentListResponse,
    KnowledgeDocumentResponse,
    KnowledgeSearchRequest,
    KnowledgeSearchResponse,
)
from backend.schemas.workflow import ActionApprovalResponse, ApprovalDecisionRequest
from backend.services.approval_service import (
    ApprovalError,
    approve_action,
    list_approvals,
    reject_action,
)
from backend.services.assistant_service import chat_with_assistant, stream_assistant_chat
from backend.services.audit_service import list_audit_logs, record_audit_event
from backend.services.metrics_service import compute_dashboard_metrics
from backend.services.incident_service import (
    get_incident_detail,
    list_incidents,
    update_incident_status,
)
from backend.services.job_service import (
    create_analysis_job,
    execute_analysis_job,
    get_job_status,
)
from config.settings import Settings, get_settings

router = APIRouter(prefix="/api/v1", tags=["v1"])
audit_logger = logging.getLogger("audit.api")

_LOG_UPLOAD_MAX_BYTES = 5 * 1024 * 1024  # 5 MB
_ALLOWED_LOG_EXTENSIONS = {".log", ".txt", ".json"}


def get_configured_llm(settings: Settings = Depends(get_settings)) -> LLMProvider:
    """Resolve the active LLMProvider from configuration."""
    return get_llm_provider(settings)


@lru_cache(maxsize=1)
def _cached_vector_store(persist_dir: str, embedding_provider_name: str) -> ChromaVectorStore:
    settings = get_settings()
    embedder = get_embedding_provider(settings)
    return ChromaVectorStore(persist_dir=persist_dir, embedder=embedder)


def get_rag_engine(settings: Settings = Depends(get_settings)) -> RAGEngine:
    """Resolve the singleton RAGEngine backed by persistent ChromaDB."""
    store = _cached_vector_store(settings.chroma_persist_dir, settings.embedding_provider)
    return RAGEngine(vector_store=store)


@router.get("/health", response_model=HealthResponse)
def health_check(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> HealthResponse:
    """Verify API and database connectivity."""
    db.execute(text("SELECT 1"))
    return HealthResponse(
        status="ok",
        environment=settings.app_env,
        llm_provider=settings.llm_provider,
        database="ok",
    )


@router.post("/auth/login", response_model=TokenResponse)
@limiter.limit("20/minute")
def login(
    request: Request,
    payload: LoginRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> TokenResponse:
    """Authenticate user credentials and issue a role-scoped JWT Bearer token."""
    user = authenticate_user(payload.username, payload.password, settings=settings)
    if user is None:
        record_audit_event(
            db,
            who=payload.username,
            what="auth.login",
            outcome="failure",
            details="Invalid credentials",
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )
    token = create_access_token(user, settings=settings)
    record_audit_event(
        db,
        who=user.username,
        what="auth.login",
        outcome="success",
        details=f"role={user.role}",
    )
    return TokenResponse(
        access_token=token,
        expires_in_minutes=settings.jwt_expire_minutes,
        username=user.username,
        role=user.role,
    )


@router.post(
    "/incidents/analyze",
    response_model=JobCreatedResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
@limiter.limit("30/minute")
def analyze_incident(
    request: Request,
    payload: AnalyzeIncidentRequest,
    background_tasks: BackgroundTasks,
    user: UserIdentity = Depends(require_role("analyst", "approver")),
    db: Session = Depends(get_db),
    session_factory: sessionmaker[Session] = Depends(get_session_factory),
    llm_provider: LLMProvider = Depends(get_configured_llm),
    rag_engine: RAGEngine = Depends(get_rag_engine),
) -> JobCreatedResponse:
    """Queue an incident analysis job and return a job_id for polling."""
    job = create_analysis_job(db, created_by=user.username)
    background_tasks.add_task(
        execute_analysis_job,
        job_id=job.job_id,
        request=payload,
        session_factory=session_factory,
        llm_provider=llm_provider,
        rag_engine=rag_engine,
    )
    audit_logger.info("incident_analyze_queued job_id=%s user=%s", job.job_id, user.username)
    record_audit_event(
        db,
        who=user.username,
        what="incident.analyze_queued",
        outcome="success",
        details=f"job_id={job.job_id}, source={payload.source}",
    )
    return job


@router.post(
    "/incidents/upload",
    response_model=JobCreatedResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
@limiter.limit("20/minute")
async def upload_incident_log_file(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    source: str = Form(default="file-upload"),
    title: str | None = Form(default=None),
    user: UserIdentity = Depends(require_role("analyst", "approver")),
    db: Session = Depends(get_db),
    session_factory: sessionmaker[Session] = Depends(get_session_factory),
    llm_provider: LLMProvider = Depends(get_configured_llm),
    rag_engine: RAGEngine = Depends(get_rag_engine),
) -> JobCreatedResponse:
    """Upload a .log/.txt/.json file and queue async incident analysis."""
    filename = file.filename or "upload.log"
    ext = Path(filename).suffix.lower()
    if ext not in _ALLOWED_LOG_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported log file extension '{ext}'. Allowed: .log, .txt, .json",
        )
    content = await file.read()
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded log file is empty.")
    if len(content) > _LOG_UPLOAD_MAX_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded log file exceeds 5 MB limit.",
        )

    raw_text = content.decode("utf-8", errors="replace")[:200_000]
    req_payload = AnalyzeIncidentRequest(raw_logs=raw_text, title=title, source=source)
    job = create_analysis_job(db, created_by=user.username)
    background_tasks.add_task(
        execute_analysis_job,
        job_id=job.job_id,
        request=req_payload,
        session_factory=session_factory,
        llm_provider=llm_provider,
        rag_engine=rag_engine,
    )
    audit_logger.info(
        "incident_file_upload_queued job_id=%s filename=%s user=%s",
        job.job_id,
        filename,
        user.username,
    )
    record_audit_event(
        db,
        who=user.username,
        what="incident.upload_queued",
        outcome="success",
        details=f"job_id={job.job_id}, filename={filename}",
    )
    return job


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
def poll_job_status(
    job_id: str,
    _user: UserIdentity = Depends(require_role("viewer", "analyst", "approver")),
    db: Session = Depends(get_db),
) -> JobStatusResponse:
    """Poll status and result for a queued/completed incident analysis job."""
    job = get_job_status(db, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    return job


@router.get("/incidents", response_model=IncidentListResponse)
def get_incidents(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    status_filter: str | None = Query(default=None, alias="status"),
    severity: str | None = Query(default=None),
    category: str | None = Query(default=None),
    source: str | None = Query(default=None),
    start_date: datetime | None = Query(default=None),
    end_date: datetime | None = Query(default=None),
    _user: UserIdentity = Depends(require_role("viewer", "analyst", "approver")),
    db: Session = Depends(get_db),
) -> IncidentListResponse:
    """List persisted incidents with pagination and filtering."""
    return list_incidents(
        db=db,
        limit=limit,
        offset=offset,
        status_filter=status_filter,
        severity=severity,
        category=category,
        source=source,
        start_date=start_date,
        end_date=end_date,
    )


@router.get("/incidents/{incident_id}", response_model=IncidentDetailResponse)
def get_incident(
    incident_id: str,
    _user: UserIdentity = Depends(require_role("viewer", "analyst", "approver")),
    db: Session = Depends(get_db),
) -> IncidentDetailResponse:
    """Retrieve full details for a single incident."""
    detail = get_incident_detail(db, incident_id)
    if detail is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Incident not found.")
    return detail


@router.patch("/incidents/{incident_id}/status", response_model=IncidentSummary)
def patch_incident_status(
    incident_id: str,
    payload: IncidentStatusUpdateRequest,
    user: UserIdentity = Depends(require_role("analyst", "approver")),
    db: Session = Depends(get_db),
) -> IncidentSummary:
    """Update incident workflow status."""
    updated = update_incident_status(db, incident_id, payload.status)
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Incident not found.")
    audit_logger.info(
        "incident_status_updated incident_id=%s status=%s user=%s",
        incident_id,
        payload.status,
        user.username,
    )
    record_audit_event(
        db,
        who=user.username,
        what="incident.status_updated",
        outcome="success",
        details=f"incident_id={incident_id}, status={payload.status}",
    )
    return updated


@router.post(
    "/knowledge/upload",
    response_model=KnowledgeDocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
@limiter.limit("20/minute")
async def upload_knowledge_document(
    request: Request,
    file: UploadFile = File(...),
    user: UserIdentity = Depends(require_role("analyst", "approver")),
    db: Session = Depends(get_db),
    rag: RAGEngine = Depends(get_rag_engine),
) -> KnowledgeDocumentResponse:
    """Upload and index a PDF, TXT, or MD troubleshooting document."""
    content = await file.read()
    try:
        doc = rag.ingest_document(
            db=db,
            filename=file.filename or "untitled.txt",
            content=content,
        )
        audit_logger.info(
            "knowledge_uploaded doc_id=%s name=%s user=%s",
            doc.document_id,
            doc.document_name,
            user.username,
        )
        record_audit_event(
            db,
            who=user.username,
            what="knowledge.upload",
            outcome="success",
            details=f"document_id={doc.document_id}, name={doc.document_name}",
        )
        return doc
    except DocumentValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("/knowledge", response_model=KnowledgeDocumentListResponse)
def list_knowledge_documents(
    _user: UserIdentity = Depends(require_role("viewer", "analyst", "approver")),
    db: Session = Depends(get_db),
    rag: RAGEngine = Depends(get_rag_engine),
) -> KnowledgeDocumentListResponse:
    """List ingested knowledge base documents."""
    return rag.list_documents(db=db)


@router.delete("/knowledge/{document_id}", status_code=status.HTTP_200_OK)
def delete_knowledge_document(
    document_id: str,
    user: UserIdentity = Depends(require_role("analyst", "approver")),
    db: Session = Depends(get_db),
    rag: RAGEngine = Depends(get_rag_engine),
) -> dict[str, str]:
    """Delete a knowledge base document and remove its vectors from ChromaDB."""
    deleted = rag.delete_document(db=db, document_id=document_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    audit_logger.info("knowledge_deleted doc_id=%s user=%s", document_id, user.username)
    record_audit_event(
        db,
        who=user.username,
        what="knowledge.delete",
        outcome="success",
        details=f"document_id={document_id}",
    )
    return {"status": "deleted", "document_id": document_id}


@router.post("/knowledge/search", response_model=KnowledgeSearchResponse)
def search_knowledge_base(
    payload: KnowledgeSearchRequest,
    _user: UserIdentity = Depends(require_role("viewer", "analyst", "approver")),
    rag: RAGEngine = Depends(get_rag_engine),
) -> KnowledgeSearchResponse:
    """Run semantic search over indexed troubleshooting runbooks."""
    return rag.search(payload)


@router.post("/knowledge/answer", response_model=GroundedRAGAnswer)
def answer_with_knowledge(
    payload: KnowledgeSearchRequest,
    _user: UserIdentity = Depends(require_role("viewer", "analyst", "approver")),
    rag: RAGEngine = Depends(get_rag_engine),
    llm_provider: LLMProvider = Depends(get_configured_llm),
) -> GroundedRAGAnswer:
    """Answer a troubleshooting question strictly from retrieved chunks with verified citations."""
    return rag.answer_query(
        query=payload.query,
        llm_provider=llm_provider,
        top_k=payload.top_k,
        min_score=payload.min_score,
        document_type=payload.document_type,
    )


@router.post("/assistant/chat", response_model=AssistantChatResponse)
@limiter.limit("30/minute")
def assistant_chat(
    request: Request,
    payload: AssistantChatRequest,
    _user: UserIdentity = Depends(require_role("viewer", "analyst", "approver")),
    db: Session = Depends(get_db),
    llm_provider: LLMProvider = Depends(get_configured_llm),
    rag: RAGEngine = Depends(get_rag_engine),
) -> AssistantChatResponse:
    """Grounded AI assistant chat combining optional incident context and RAG knowledge."""
    return chat_with_assistant(
        db=db,
        request=payload,
        llm_provider=llm_provider,
        rag_engine=rag,
    )


@router.post("/assistant/chat/stream")
@limiter.limit("30/minute")
def assistant_chat_stream(
    request: Request,
    payload: AssistantChatRequest,
    _user: UserIdentity = Depends(require_role("viewer", "analyst", "approver")),
    db: Session = Depends(get_db),
    llm_provider: LLMProvider = Depends(get_configured_llm),
    rag: RAGEngine = Depends(get_rag_engine),
) -> StreamingResponse:
    """Stream grounded AI assistant responses over Server-Sent Events (SSE)."""
    return StreamingResponse(
        stream_assistant_chat(
            db=db,
            request=payload,
            llm_provider=llm_provider,
            rag_engine=rag,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/actions", response_model=list[ActionApprovalResponse])
def get_action_approvals(
    incident_id: str | None = Query(default=None),
    approval_status: str | None = Query(default=None),
    _user: UserIdentity = Depends(require_role("viewer", "analyst", "approver")),
    db: Session = Depends(get_db),
) -> list[ActionApprovalResponse]:
    """List proposed actions and their approval status."""
    return list_approvals(db=db, incident_id=incident_id, approval_status=approval_status)


@router.post("/actions/{action_id}/approve", response_model=ActionApprovalResponse)
def approve_proposed_action(
    action_id: str,
    decision: ApprovalDecisionRequest | None = None,
    user: UserIdentity = Depends(require_role("approver")),
    db: Session = Depends(get_db),
) -> ActionApprovalResponse:
    """Approve a pending action (approver role required) and execute via allowlist."""
    comment = decision.comment if decision else None
    try:
        res = approve_action(db=db, action_id=action_id, actor=user.username, comment=comment)
        audit_logger.info("action_approved action_id=%s actor=%s", action_id, user.username)
        record_audit_event(
            db,
            who=user.username,
            what="action.approve",
            outcome="success",
            details=f"action_id={action_id}, type={res.action_type}",
        )
        return res
    except ApprovalError as exc:
        record_audit_event(
            db,
            who=user.username,
            what="action.approve",
            outcome="failure",
            details=f"action_id={action_id}, error={exc}",
        )
        code = status.HTTP_404_NOT_FOUND if "not found" in str(exc).lower() else status.HTTP_400_BAD_REQUEST
        raise HTTPException(status_code=code, detail=str(exc)) from exc


@router.post("/actions/{action_id}/reject", response_model=ActionApprovalResponse)
def reject_proposed_action(
    action_id: str,
    decision: ApprovalDecisionRequest | None = None,
    user: UserIdentity = Depends(require_role("approver")),
    db: Session = Depends(get_db),
) -> ActionApprovalResponse:
    """Reject a pending action (approver role required) without execution."""
    comment = decision.comment if decision else None
    try:
        res = reject_action(db=db, action_id=action_id, actor=user.username, comment=comment)
        audit_logger.info("action_rejected action_id=%s actor=%s", action_id, user.username)
        record_audit_event(
            db,
            who=user.username,
            what="action.reject",
            outcome="success",
            details=f"action_id={action_id}",
        )
        return res
    except ApprovalError as exc:
        record_audit_event(
            db,
            who=user.username,
            what="action.reject",
            outcome="failure",
            details=f"action_id={action_id}, error={exc}",
        )
        code = status.HTTP_404_NOT_FOUND if "not found" in str(exc).lower() else status.HTTP_400_BAD_REQUEST
        raise HTTPException(status_code=code, detail=str(exc)) from exc


@router.get("/audit-logs", response_model=AuditLogListResponse)
def get_audit_logs(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    who: str | None = Query(default=None),
    what: str | None = Query(default=None),
    _user: UserIdentity = Depends(require_role("analyst", "approver")),
    db: Session = Depends(get_db),
) -> AuditLogListResponse:
    """Query persistent audit log records (analyst or approver role required)."""
    return list_audit_logs(db=db, limit=limit, offset=offset, who=who, what=what)


@router.get("/metrics/overview", response_model=DashboardMetricsResponse)
def get_dashboard_metrics(
    window: str = Query(default="24h", pattern="^(1h|24h|7d|all)$"),
    source: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    _user: UserIdentity = Depends(require_role("viewer", "analyst", "approver")),
    db: Session = Depends(get_db),
) -> DashboardMetricsResponse:
    """Compute live database KPIs and distributions for the Streamlit Command Center."""
    return compute_dashboard_metrics(db=db, window=window, source=source, severity=severity)
