"""API tests for Phase 8 JWT RBAC, async uploads, incident detail/filtering, and assistant chat."""

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from backend.api.routes import get_rag_engine
from backend.database.session import build_engine, get_db, get_session_factory, init_db
from backend.main import app
from backend.rag.embeddings import DeterministicMockEmbedder
from backend.rag.rag_engine import RAGEngine
from backend.rag.vector_store import ChromaVectorStore


def _token(client: TestClient, username: str) -> dict[str, str]:
    resp = client.post(
        "/api/v1/auth/login",
        json={"username": username, "password": "DevPass123!"},
    )
    assert resp.status_code == 200
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


@pytest.fixture()
def api_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    db_file = tmp_path / "phase8.db"
    test_engine = build_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(test_engine)
    TestingSessionLocal = sessionmaker(
        bind=test_engine, autocommit=False, autoflush=False, class_=Session
    )
    store = ChromaVectorStore(
        persist_dir=str(tmp_path / "chroma_p8"),
        embedder=DeterministicMockEmbedder(),
    )
    rag = RAGEngine(vector_store=store)

    def _override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_session_factory] = lambda: TestingSessionLocal
    app.dependency_overrides[get_rag_engine] = lambda: rag
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()
        test_engine.dispose()


def test_auth_login_failures_and_unauthenticated_rejection(api_client: TestClient) -> None:
    bad_login = api_client.post(
        "/api/v1/auth/login",
        json={"username": "analyst", "password": "wrong-password"},
    )
    assert bad_login.status_code == 401

    no_auth = api_client.get("/api/v1/incidents")
    assert no_auth.status_code == 401


def test_rbac_enforcement_across_viewer_analyst_approver(api_client: TestClient) -> None:
    viewer_h = _token(api_client, "viewer")
    analyst_h = _token(api_client, "analyst")
    approver_h = _token(api_client, "approver")

    # Viewer cannot submit analysis or upload knowledge
    r_view = api_client.post(
        "/api/v1/incidents/analyze",
        json={"raw_logs": "2026-12-07 10:00:00 ERROR Test"},
        headers=viewer_h,
    )
    assert r_view.status_code == 403

    # Analyst can analyze logs and create a pending action
    r_ana = api_client.post(
        "/api/v1/incidents/analyze",
        json={"raw_logs": "2026-12-07 10:14:22 ERROR Can't connect to MySQL server on '10.0.2.15:3306'"},
        headers=analyst_h,
    )
    assert r_ana.status_code == 202
    job_id = r_ana.json()["job_id"]
    job_res = api_client.get(f"/api/v1/jobs/{job_id}", headers=viewer_h).json()
    action_id = job_res["result"]["pending_actions"][0]["action_id"]

    # Viewer and Analyst CANNOT approve or reject actions (approver only)
    assert api_client.post(f"/api/v1/actions/{action_id}/approve", headers=viewer_h).status_code == 403
    assert api_client.post(f"/api/v1/actions/{action_id}/approve", headers=analyst_h).status_code == 403
    assert api_client.post(f"/api/v1/actions/{action_id}/reject", headers=analyst_h).status_code == 403

    # Approver succeeds
    ok = api_client.post(f"/api/v1/actions/{action_id}/approve", headers=approver_h)
    assert ok.status_code == 200
    assert ok.json()["approval_status"] == "approved"


def test_incident_upload_detail_filtering_status_and_assistant_chat(api_client: TestClient) -> None:
    analyst_h = _token(api_client, "analyst")

    # Upload knowledge runbook first
    kb_resp = api_client.post(
        "/api/v1/knowledge/upload",
        files={"file": ("mysql_runbook.md", b"# MySQL\nVerify port 3306 connectivity and pool size.", "text/markdown")},
        headers=analyst_h,
    )
    assert kb_resp.status_code == 201

    # Upload log file
    bad_file = api_client.post(
        "/api/v1/incidents/upload",
        files={"file": ("evil.exe", b"MZ", "application/octet-stream")},
        headers=analyst_h,
    )
    assert bad_file.status_code == 400

    up_resp = api_client.post(
        "/api/v1/incidents/upload",
        files={"file": ("db.log", b"2026-12-07 10:14:22 ERROR Can't connect to MySQL server on '10.0.2.15:3306'", "text/plain")},
        data={"source": "orders-db"},
        headers=analyst_h,
    )
    assert up_resp.status_code == 202
    job_id = up_resp.json()["job_id"]
    job_data = api_client.get(f"/api/v1/jobs/{job_id}", headers=analyst_h).json()
    inc_id = job_data["incident_id"]

    # Filtering
    filtered = api_client.get(
        "/api/v1/incidents",
        params={"severity": "critical", "category": "database_connection", "source": "orders-db"},
        headers=analyst_h,
    )
    assert filtered.status_code == 200
    assert filtered.json()["total"] == 1

    # Detail
    detail = api_client.get(f"/api/v1/incidents/{inc_id}", headers=analyst_h)
    assert detail.status_code == 200
    assert detail.json()["incident_id"] == inc_id
    assert len(detail.json()["workflow_trace"]) == 9

    # Status update
    patch_resp = api_client.patch(
        f"/api/v1/incidents/{inc_id}/status",
        json={"status": "closed"},
        headers=analyst_h,
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["status"] == "closed"

    # Assistant chat grounded in incident + RAG
    chat_resp = api_client.post(
        "/api/v1/assistant/chat",
        json={"message": "How do I check MySQL port 3306?", "incident_id": inc_id},
        headers=analyst_h,
    )
    assert chat_resp.status_code == 200
    chat_body = chat_resp.json()
    assert chat_body["incident_id"] == inc_id
    assert len(chat_body["citations"]) >= 1
    assert api_client.get("/api/v1/jobs/does-not-exist", headers=analyst_h).status_code == 404

    # Persistent audit trail should capture login, upload, status update
    audits = api_client.get("/api/v1/audit-logs", headers=analyst_h)
    assert audits.status_code == 200
    events = {item["what"] for item in audits.json()["items"]}
    assert {"auth.login", "knowledge.upload", "incident.upload_queued", "incident.status_updated"}.issubset(events)

    # Dashboard overview metrics computed from DB
    metrics = api_client.get("/api/v1/metrics/overview", params={"window": "24h"}, headers=analyst_h)
    assert metrics.status_code == 200
    m = metrics.json()
    assert m["total_incidents"] == 1
    assert m["pending_approvals"] == 1
    assert m["verified_recommendation_rate"] == 1.0
    assert m["top_hypothesis"] is not None
    assert m["top_hypothesis"]["incident_id"] == inc_id
