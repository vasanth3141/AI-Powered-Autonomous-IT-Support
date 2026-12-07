"""HTTP client wrapper for communicating with the FastAPI backend."""

import json
import os
import time
from collections.abc import Iterator
from typing import Any

import httpx
import streamlit as st


def _normalize_base_url(raw_url: str) -> str:
    cleaned = raw_url.strip().rstrip("/")
    if not cleaned:
        return "http://127.0.0.1:8000"
    if not cleaned.startswith(("http://", "https://")):
        return f"http://{cleaned}"
    return cleaned


def _request_timeout(default_seconds: float) -> float:
    raw = os.getenv("API_REQUEST_TIMEOUT", "").strip()
    if not raw:
        return default_seconds
    try:
        return max(default_seconds, float(raw))
    except ValueError:
        return default_seconds


API_BASE_URL = _normalize_base_url(os.getenv("API_BASE_URL", "http://127.0.0.1:8000"))
API_ERRORS: tuple[type[Exception], ...] = (
    httpx.HTTPError,
    ValueError,
    RuntimeError,
    TimeoutError,
    KeyError,
)


def auth_headers() -> dict[str, str]:
    token = st.session_state.get("access_token")
    return {"Authorization": f"Bearer {token}"} if token else {}


def fetch_health() -> dict[str, Any] | None:
    try:
        resp = httpx.get(f"{API_BASE_URL}/api/v1/health", timeout=_request_timeout(3.0))
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPError:
        return None


def login(username: str, password: str) -> dict[str, Any]:
    resp = httpx.post(
        f"{API_BASE_URL}/api/v1/auth/login",
        json={"username": username, "password": password},
        timeout=_request_timeout(5.0),
    )
    resp.raise_for_status()
    return resp.json()


def fetch_overview_metrics(
    *, window: str = "24h", source: str | None = None, severity: str | None = None
) -> dict[str, Any]:
    params: dict[str, str] = {"window": window}
    if source and source != "all":
        params["source"] = source
    if severity and severity != "all":
        params["severity"] = severity
    resp = httpx.get(
        f"{API_BASE_URL}/api/v1/metrics/overview",
        params=params,
        headers=auth_headers(),
        timeout=_request_timeout(5.0),
    )
    resp.raise_for_status()
    return resp.json()


def fetch_incidents(
    *,
    limit: int = 50,
    offset: int = 0,
    status_filter: str | None = None,
    severity: str | None = None,
    category: str | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {"limit": limit, "offset": offset}
    if status_filter and status_filter != "all":
        params["status"] = status_filter
    if severity and severity != "all":
        params["severity"] = severity
    if category and category != "all":
        params["category"] = category
    if source and source != "all":
        params["source"] = source
    resp = httpx.get(
        f"{API_BASE_URL}/api/v1/incidents",
        params=params,
        headers=auth_headers(),
        timeout=_request_timeout(5.0),
    )
    resp.raise_for_status()
    return resp.json()


def fetch_incident_detail(incident_id: str) -> dict[str, Any]:
    resp = httpx.get(
        f"{API_BASE_URL}/api/v1/incidents/{incident_id}",
        headers=auth_headers(),
        timeout=_request_timeout(5.0),
    )
    resp.raise_for_status()
    return resp.json()


def update_incident_status(incident_id: str, new_status: str) -> dict[str, Any]:
    resp = httpx.patch(
        f"{API_BASE_URL}/api/v1/incidents/{incident_id}/status",
        json={"status": new_status},
        headers=auth_headers(),
        timeout=_request_timeout(5.0),
    )
    resp.raise_for_status()
    return resp.json()


def submit_log_analysis(raw_logs: str, *, source: str = "manual", title: str | None = None) -> dict[str, Any]:
    resp = httpx.post(
        f"{API_BASE_URL}/api/v1/incidents/analyze",
        json={"raw_logs": raw_logs, "source": source, "title": title or None},
        headers=auth_headers(),
        timeout=_request_timeout(10.0),
    )
    resp.raise_for_status()
    return poll_job(resp.json()["job_id"])


def upload_log_file(filename: str, content: bytes, *, source: str = "file-upload") -> dict[str, Any]:
    resp = httpx.post(
        f"{API_BASE_URL}/api/v1/incidents/upload",
        files={"file": (filename, content, "text/plain")},
        data={"source": source},
        headers=auth_headers(),
        timeout=_request_timeout(10.0),
    )
    resp.raise_for_status()
    return poll_job(resp.json()["job_id"])


def poll_job(job_id: str, timeout_sec: float = 20.0) -> dict[str, Any]:
    deadline = time.monotonic() + _request_timeout(timeout_sec)
    while time.monotonic() < deadline:
        resp = httpx.get(
            f"{API_BASE_URL}/api/v1/jobs/{job_id}",
            headers=auth_headers(),
            timeout=_request_timeout(5.0),
        )
        resp.raise_for_status()
        data = resp.json()
        if data["status"] == "completed":
            return data["result"]
        if data["status"] == "failed":
            raise RuntimeError(data.get("error_message") or "Analysis job failed.")
        time.sleep(0.35)
    raise TimeoutError("Timed out polling background analysis job.")


def fetch_approvals(
    *, incident_id: str | None = None, approval_status: str | None = None
) -> list[dict[str, Any]]:
    params: dict[str, str] = {}
    if incident_id:
        params["incident_id"] = incident_id
    if approval_status:
        params["approval_status"] = approval_status
    resp = httpx.get(
        f"{API_BASE_URL}/api/v1/actions",
        params=params,
        headers=auth_headers(),
        timeout=_request_timeout(5.0),
    )
    resp.raise_for_status()
    return resp.json()


def decide_action(action_id: str, decision: str, comment: str | None = None) -> dict[str, Any]:
    resp = httpx.post(
        f"{API_BASE_URL}/api/v1/actions/{action_id}/{decision}",
        json={"comment": comment or None},
        headers=auth_headers(),
        timeout=_request_timeout(10.0),
    )
    resp.raise_for_status()
    return resp.json()


def fetch_knowledge_docs() -> dict[str, Any]:
    resp = httpx.get(
        f"{API_BASE_URL}/api/v1/knowledge",
        headers=auth_headers(),
        timeout=_request_timeout(5.0),
    )
    resp.raise_for_status()
    return resp.json()


def upload_knowledge_doc(filename: str, content: bytes) -> dict[str, Any]:
    resp = httpx.post(
        f"{API_BASE_URL}/api/v1/knowledge/upload",
        files={"file": (filename, content)},
        headers=auth_headers(),
        timeout=_request_timeout(15.0),
    )
    resp.raise_for_status()
    return resp.json()


def delete_knowledge_doc(document_id: str) -> dict[str, Any]:
    resp = httpx.delete(
        f"{API_BASE_URL}/api/v1/knowledge/{document_id}",
        headers=auth_headers(),
        timeout=_request_timeout(5.0),
    )
    resp.raise_for_status()
    return resp.json()


def search_knowledge(query: str, *, top_k: int = 5, doc_type: str | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {"query": query, "top_k": top_k, "min_score": 0.05}
    if doc_type and doc_type != "all":
        payload["document_type"] = doc_type
    resp = httpx.post(
        f"{API_BASE_URL}/api/v1/knowledge/search",
        json=payload,
        headers=auth_headers(),
        timeout=_request_timeout(10.0),
    )
    resp.raise_for_status()
    return resp.json()


def ask_assistant(message: str, *, incident_id: str | None = None) -> dict[str, Any]:
    resp = httpx.post(
        f"{API_BASE_URL}/api/v1/assistant/chat",
        json={"message": message, "incident_id": incident_id or None, "top_k": 4},
        headers=auth_headers(),
        timeout=_request_timeout(15.0),
    )
    resp.raise_for_status()
    return resp.json()


def stream_assistant(
    message: str,
    *,
    incident_id: str | None = None,
    meta_out: dict[str, Any] | None = None,
) -> Iterator[str]:
    """Stream grounded assistant tokens over SSE from POST /api/v1/assistant/chat/stream."""
    with httpx.stream(
        "POST",
        f"{API_BASE_URL}/api/v1/assistant/chat/stream",
        json={"message": message, "incident_id": incident_id or None, "top_k": 4},
        headers=auth_headers(),
        timeout=_request_timeout(30.0),
    ) as resp:
        resp.raise_for_status()
        current_event = "message"
        for line in resp.iter_lines():
            if not line:
                continue
            if line.startswith("event:"):
                current_event = line.removeprefix("event:").strip()
                continue
            if line.startswith("data:"):
                raw_data = line.removeprefix("data:").strip()
                payload = json.loads(raw_data)
                if current_event == "metadata" and meta_out is not None:
                    meta_out.update(payload)
                elif current_event == "token":
                    delta = str(payload.get("delta", ""))
                    if delta:
                        yield delta
                elif current_event == "error":
                    raise RuntimeError(str(payload.get("detail", "Stream error")))


def fetch_audit_logs(limit: int = 50) -> dict[str, Any]:
    resp = httpx.get(
        f"{API_BASE_URL}/api/v1/audit-logs",
        params={"limit": limit},
        headers=auth_headers(),
        timeout=_request_timeout(5.0),
    )
    resp.raise_for_status()
    return resp.json()
