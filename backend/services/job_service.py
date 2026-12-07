"""Background job creation, execution, and polling service."""

import logging
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from backend.database.models import AnalysisJob
from backend.llm.base import LLMProvider
from backend.rag.rag_engine import RAGEngine
from backend.schemas.incident import AnalyzeIncidentRequest, IncidentAnalysisResponse
from backend.schemas.job import JobCreatedResponse, JobStatusResponse
from backend.services.incident_service import analyze_and_store_incident

logger = logging.getLogger(__name__)


def create_analysis_job(db: Session, *, created_by: str) -> JobCreatedResponse:
    """Create a queued AnalysisJob row and return its job_id."""
    job = AnalysisJob(status="queued", created_by=created_by)
    db.add(job)
    db.commit()
    db.refresh(job)
    return JobCreatedResponse(job_id=job.job_id, status="queued", created_at=job.created_at)


def execute_analysis_job(
    *,
    job_id: str,
    request: AnalyzeIncidentRequest,
    session_factory: sessionmaker[Session],
    llm_provider: LLMProvider,
    rag_engine: RAGEngine | None = None,
) -> None:
    """Run the 9-node incident workflow inside an isolated DB session and persist job outcome."""
    with session_factory() as db:
        job = db.scalar(select(AnalysisJob).where(AnalysisJob.job_id == job_id))
        if job is None:
            logger.error("Background job_id=%s not found", job_id)
            return

        job.status = "running"
        db.commit()

        try:
            result = analyze_and_store_incident(
                request=request,
                db=db,
                llm_provider=llm_provider,
                rag_engine=rag_engine,
            )
            job.status = "completed"
            job.incident_id = result.incident_id
            job.result_payload = result.model_dump(mode="json")
            job.completed_at = datetime.now(timezone.utc)
            db.commit()
            logger.info("Completed background job_id=%s incident_id=%s", job_id, result.incident_id)
        except Exception as exc:
            db.rollback()
            logger.exception("Background job_id=%s failed: %s", job_id, exc)
            failed_job = db.scalar(select(AnalysisJob).where(AnalysisJob.job_id == job_id))
            if failed_job is not None:
                failed_job.status = "failed"
                failed_job.error_message = "Analysis job failed. Check server logs for details."
                failed_job.completed_at = datetime.now(timezone.utc)
                db.commit()


def get_job_status(db: Session, job_id: str) -> JobStatusResponse | None:
    """Retrieve current status and result (if completed) for a job_id."""
    job = db.scalar(select(AnalysisJob).where(AnalysisJob.job_id == job_id))
    if job is None:
        return None
    parsed_result = (
        IncidentAnalysisResponse.model_validate(job.result_payload)
        if job.result_payload
        else None
    )
    return JobStatusResponse(
        job_id=job.job_id,
        status=job.status,  # type: ignore[arg-type]
        incident_id=job.incident_id,
        result=parsed_result,
        error_message=job.error_message,
        created_by=job.created_by,
        created_at=job.created_at,
        completed_at=job.completed_at,
    )
