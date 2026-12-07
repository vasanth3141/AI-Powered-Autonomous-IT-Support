"""API integration tests for async log analysis, redaction, persistence, and approvals."""

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from backend.api.routes import get_rag_engine
from backend.database.models import Incident
from backend.database.session import build_engine, get_db, get_session_factory, init_db
from backend.main import app
from backend.rag.embeddings import DeterministicMockEmbedder
from backend.rag.rag_engine import RAGEngine
from backend.rag.vector_store import ChromaVectorStore


def _login_headers(client: TestClient, username: str = "approver") -> dict[str, str]:
    resp = client.post(
        "/api/v1/auth/login",
        json={"username": username, "password": "DevPass123!"},
    )
    assert resp.status_code == 200
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def db_and_client(tmp_path: Path) -> Generator[tuple[sessionmaker[Session], TestClient], None, None]:
    """Provide a TestClient and session factory backed by isolated temporary SQLite & Chroma."""
    db_file = tmp_path / "test_thin_slice.db"
    test_engine = build_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(test_engine)
    TestingSessionLocal = sessionmaker(
        bind=test_engine, autocommit=False, autoflush=False, class_=Session
    )
    store = ChromaVectorStore(
        persist_dir=str(tmp_path / "chroma_thin"),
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
        with TestClient(app) as test_client:
            yield TestingSessionLocal, test_client
    finally:
        app.dependency_overrides.clear()
        test_engine.dispose()


def test_health_endpoint(db_and_client: tuple[sessionmaker[Session], TestClient]) -> None:
    _, client = db_and_client
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["llm_provider"] == "mock"


def test_analyze_poll_list_and_approve_action_roundtrip(
    db_and_client: tuple[sessionmaker[Session], TestClient],
) -> None:
    _, client = db_and_client
    headers = _login_headers(client, "approver")
    payload = {
        "raw_logs": (
            "2026-12-07 10:14:22 ERROR [orders-api] OperationalError: "
            "(2003, \"Can't connect to MySQL server on '10.0.2.15:3306'\")\n"
            "2026-12-07 10:14:23 ERROR [orders-api] OperationalError: "
            "(2003, \"Can't connect to MySQL server on '10.0.2.15:3306'\")"
        ),
        "source": "orders-api",
    }
    create_resp = client.post("/api/v1/incidents/analyze", json=payload, headers=headers)
    assert create_resp.status_code == 202
    job_id = create_resp.json()["job_id"]

    job_resp = client.get(f"/api/v1/jobs/{job_id}", headers=headers)
    assert job_resp.status_code == 200
    job_body = job_resp.json()
    assert job_body["status"] == "completed"
    created = job_body["result"]

    assert created["category"] == "database_connection"
    assert created["severity"] == "critical"
    assert created["status"] == "awaiting_approval"
    assert created["parsed_count"] == 2
    assert created["unique_count"] == 1
    assert created["duplicate_count"] == 1
    assert created["parser_used"] == "plain_text"
    assert created["model_name"] == "mock-sre-analyzer-v1"
    assert len(created["workflow_trace"]) == 9
    assert len(created["pending_actions"]) == 1

    action_id = created["pending_actions"][0]["action_id"]
    approve_resp = client.post(
        f"/api/v1/actions/{action_id}/approve",
        json={"comment": "Confirmed read-only probe"},
        headers=headers,
    )
    assert approve_resp.status_code == 200
    assert approve_resp.json()["approval_status"] == "approved"

    list_resp = client.get("/api/v1/incidents", headers=headers)
    assert list_resp.status_code == 200
    listed = list_resp.json()
    assert listed["total"] == 1
    assert listed["items"][0]["incident_id"] == created["incident_id"]
    assert listed["items"][0]["status"] == "resolved"


def test_analyze_redacts_secrets_before_persistence(
    db_and_client: tuple[sessionmaker[Session], TestClient],
) -> None:
    SessionFactory, client = db_and_client
    headers = _login_headers(client, "analyst")
    payload = {
        "raw_logs": (
            "2026-12-07 10:30:01 ERROR [auth-svc] Login failed for bob@example.com "
            "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJib2IifQ.secret_sig "
            "password=top_secret_pw"
        ),
        "source": "auth-svc",
    }
    resp = client.post("/api/v1/incidents/analyze", json=payload, headers=headers)
    assert resp.status_code == 202
    job_resp = client.get(f"/api/v1/jobs/{resp.json()['job_id']}", headers=headers)
    body = job_resp.json()["result"]
    assert body["category"] == "auth_failure"
    assert body["redaction_count"] >= 3

    with SessionFactory() as session:
        stored = session.scalar(select(Incident).where(Incident.incident_id == body["incident_id"]))
        assert stored is not None
        assert "top_secret_pw" not in stored.description
        assert "bob@example.com" not in stored.description
        assert "secret_sig" not in stored.description


def test_analyze_rejects_empty_logs(db_and_client: tuple[sessionmaker[Session], TestClient]) -> None:
    _, client = db_and_client
    headers = _login_headers(client, "analyst")
    resp = client.post("/api/v1/incidents/analyze", json={"raw_logs": ""}, headers=headers)
    assert resp.status_code == 422
