"""Human-in-the-loop approval and allowlist-only safe action execution service."""

import logging
from collections.abc import Callable
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.database.models import ActionApproval, Incident
from backend.schemas.workflow import ActionApprovalResponse

logger = logging.getLogger(__name__)


class ApprovalError(ValueError):
    """Raised when an approval transition or action is invalid."""


def _exec_check_db_connection(action: ActionApproval) -> str:
    return (
        f"[SIMULATED READ-ONLY CHECK] Verified database TCP socket and pool probe for "
        f"incident {action.incident_id[:8]} ({action.command_preview})."
    )


def _exec_restart_service(action: ActionApproval) -> str:
    return (
        f"[SIMULATED SAFE ACTION] Scheduled graceful rolling restart for "
        f"incident {action.incident_id[:8]} ({action.command_preview})."
    )


def _exec_clear_cache(action: ActionApproval) -> str:
    return (
        f"[SIMULATED SAFE ACTION] Flushed non-critical worker cache for "
        f"incident {action.incident_id[:8]} ({action.command_preview})."
    )


def _exec_update_config(action: ActionApproval) -> str:
    return (
        f"[SIMULATED SAFE ACTION] Validated and staged configuration defaults for "
        f"incident {action.incident_id[:8]} ({action.command_preview})."
    )


# Explicit allowlist: arbitrary shell execution is strictly forbidden.
ALLOWLIST_HANDLERS: dict[str, Callable[[ActionApproval], str]] = {
    "check_db_connection": _exec_check_db_connection,
    "restart_service": _exec_restart_service,
    "clear_cache": _exec_clear_cache,
    "update_config": _exec_update_config,
}


def list_approvals(
    db: Session,
    *,
    incident_id: str | None = None,
    approval_status: str | None = None,
) -> list[ActionApprovalResponse]:
    """List action approvals filtered optionally by incident_id or approval_status."""
    stmt = select(ActionApproval).order_by(ActionApproval.created_at.desc())
    if incident_id:
        stmt = stmt.where(ActionApproval.incident_id == incident_id)
    if approval_status:
        stmt = stmt.where(ActionApproval.approval_status == approval_status)
    rows = db.scalars(stmt).all()
    return [ActionApprovalResponse.model_validate(r) for r in rows]


def approve_action(
    db: Session,
    *,
    action_id: str,
    actor: str,
    comment: str | None = None,
) -> ActionApprovalResponse:
    """Approve a pending action and execute it strictly via the allowlist."""
    action = db.scalar(select(ActionApproval).where(ActionApproval.action_id == action_id))
    if action is None:
        raise ApprovalError(f"Action '{action_id}' not found.")
    if action.approval_status != "pending":
        raise ApprovalError(
            f"Action '{action_id}' cannot be approved because status is '{action.approval_status}'."
        )

    handler = ALLOWLIST_HANDLERS.get(action.action_type)
    if handler is None:
        raise ApprovalError(
            f"Action type '{action.action_type}' is not in the execution allowlist."
        )

    now = datetime.now(timezone.utc)
    result_text = handler(action)
    if comment:
        result_text = f"{result_text} | Approver note: {comment}"

    action.approval_status = "approved"
    action.approved_by = actor
    action.approval_timestamp = now
    action.execution_result = result_text

    # Update parent incident status if no other pending approvals remain
    incident = db.scalar(select(Incident).where(Incident.incident_id == action.incident_id))
    if incident is not None:
        other_pending = db.scalars(
            select(ActionApproval).where(
                ActionApproval.incident_id == action.incident_id,
                ActionApproval.action_id != action_id,
                ActionApproval.approval_status == "pending",
            )
        ).all()
        if not other_pending:
            incident.status = "resolved"

    db.commit()
    db.refresh(action)
    logger.info("Approved and executed allowlisted action_id=%s type=%s by=%s", action_id, action.action_type, actor)
    return ActionApprovalResponse.model_validate(action)


def reject_action(
    db: Session,
    *,
    action_id: str,
    actor: str,
    comment: str | None = None,
) -> ActionApprovalResponse:
    """Reject a pending action without executing anything."""
    action = db.scalar(select(ActionApproval).where(ActionApproval.action_id == action_id))
    if action is None:
        raise ApprovalError(f"Action '{action_id}' not found.")
    if action.approval_status != "pending":
        raise ApprovalError(
            f"Action '{action_id}' cannot be rejected because status is '{action.approval_status}'."
        )

    now = datetime.now(timezone.utc)
    action.approval_status = "rejected"
    action.approved_by = actor
    action.approval_timestamp = now
    action.execution_result = f"Rejected by {actor}" + (f": {comment}" if comment else ".")

    incident = db.scalar(select(Incident).where(Incident.incident_id == action.incident_id))
    if incident is not None:
        incident.status = "action_rejected"

    db.commit()
    db.refresh(action)
    logger.info("Rejected action_id=%s by=%s", action_id, actor)
    return ActionApprovalResponse.model_validate(action)
