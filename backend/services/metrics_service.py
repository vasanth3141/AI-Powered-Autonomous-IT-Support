"""Database-computed KPI metrics and distributions for the Incident Command Center."""

from collections import Counter
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from backend.database.models import ActionApproval, AnalysisJob, Incident
from backend.schemas.job import DashboardMetricsResponse, TopHypothesisBanner

_WINDOW_DELTAS: dict[str, timedelta] = {
    "1h": timedelta(hours=1),
    "24h": timedelta(hours=24),
    "7d": timedelta(days=7),
}


def compute_dashboard_metrics(
    db: Session,
    *,
    window: str = "24h",
    source: str | None = None,
    severity: str | None = None,
) -> DashboardMetricsResponse:
    """Compute real KPIs, category/severity distributions, and top hypothesis from DB."""
    stmt = select(Incident).options(selectinload(Incident.analyses)).order_by(Incident.created_at.desc())
    delta = _WINDOW_DELTAS.get(window)
    if delta is not None:
        cutoff = datetime.now(timezone.utc) - delta
        stmt = stmt.where(Incident.created_at >= cutoff)
    if source and source != "all":
        stmt = stmt.where(Incident.source == source)
    if severity and severity != "all":
        stmt = stmt.where(Incident.severity == severity)

    incidents = db.scalars(stmt).all()
    all_sources = sorted({s for s in db.scalars(select(Incident.source).distinct()).all() if s})

    sev_counts = Counter(i.severity for i in incidents)
    cat_counts = Counter(i.category for i in incidents)
    status_counts = Counter(i.status for i in incidents)

    active_incidents = sum(1 for i in incidents if i.status not in {"resolved", "closed"})
    resolved_count = sum(1 for i in incidents if i.status in {"resolved", "closed"})

    confidences: list[float] = []
    verified_total = 0
    verified_passed = 0
    top_hypothesis: TopHypothesisBanner | None = None

    for inc in incidents:
        if not inc.analyses:
            continue
        latest = inc.analyses[0]
        confidences.append(float(latest.confidence_score))
        verified_total += 1
        if latest.verification_status == "passed":
            verified_passed += 1
        if top_hypothesis is None and inc.status not in {"resolved", "closed"}:
            top_hypothesis = TopHypothesisBanner(
                incident_id=inc.incident_id,
                title=inc.title,
                category=inc.category,
                severity=inc.severity,
                suspected_root_cause=latest.suspected_root_cause,
                confidence_score=float(latest.confidence_score),
                evidence_count=len(latest.supporting_evidence or []),
            )

    if top_hypothesis is None and incidents and incidents[0].analyses:
        inc = incidents[0]
        latest = inc.analyses[0]
        top_hypothesis = TopHypothesisBanner(
            incident_id=inc.incident_id,
            title=inc.title,
            category=inc.category,
            severity=inc.severity,
            suspected_root_cause=latest.suspected_root_cause,
            confidence_score=float(latest.confidence_score),
            evidence_count=len(latest.supporting_evidence or []),
        )

    pending_approvals = len(
        db.scalars(
            select(ActionApproval.action_id).where(ActionApproval.approval_status == "pending")
        ).all()
    )

    jobs = db.scalars(
        select(AnalysisJob).where(
            AnalysisJob.status == "completed",
            AnalysisJob.completed_at.is_not(None),
        )
    ).all()
    durations = [
        max(0.0, (j.completed_at - j.created_at).total_seconds())
        for j in jobs
        if j.completed_at is not None and j.created_at is not None
    ]

    avg_conf = round(sum(confidences) / len(confidences), 4) if confidences else 0.0
    avg_sec = round(sum(durations) / len(durations), 2) if durations else 0.0
    verified_rate = round(verified_passed / verified_total, 4) if verified_total else 0.0

    return DashboardMetricsResponse(
        window=window,
        total_incidents=len(incidents),
        active_incidents=active_incidents,
        critical_count=sev_counts.get("critical", 0),
        high_count=sev_counts.get("high", 0),
        resolved_count=resolved_count,
        pending_approvals=pending_approvals,
        avg_confidence=avg_conf,
        avg_analysis_seconds=avg_sec,
        verified_recommendation_rate=verified_rate,
        severity_counts=dict(sev_counts),
        category_counts=dict(cat_counts),
        status_counts=dict(status_counts),
        sources=all_sources,
        top_hypothesis=top_hypothesis,
    )
