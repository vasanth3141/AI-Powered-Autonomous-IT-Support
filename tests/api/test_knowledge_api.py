"""API integration tests for knowledge upload, listing, search, grounded answer, and deletion."""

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


def _analyst_headers(client: TestClient) -> dict[str, str]:
    resp = client.post(
        "/api/v1/auth/login",
        json={"username": "analyst", "password": "DevPass123!"},
    )
    assert resp.status_code == 200
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


@pytest.fixture()
def knowledge_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    db_file = tmp_path / "knowledge_api.db"
    test_engine = build_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(test_engine)
    TestingSessionLocal = sessionmaker(
        bind=test_engine, autocommit=False, autoflush=False, class_=Session
    )
    store = ChromaVectorStore(
        persist_dir=str(tmp_path / "chroma_api"),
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


def test_knowledge_upload_search_answer_and_delete_lifecycle(knowledge_client: TestClient) -> None:
    headers = _analyst_headers(knowledge_client)
    upload_resp = knowledge_client.post(
        "/api/v1/knowledge/upload",
        files={"file": ("http_playbook.md", b"# HTTP 502\nCheck upstream health endpoints and worker logs.", "text/markdown")},
        headers=headers,
    )
    assert upload_resp.status_code == 201
    doc = upload_resp.json()
    assert doc["document_name"] == "http_playbook.md"
    assert doc["chunk_count"] >= 1

    list_resp = knowledge_client.get("/api/v1/knowledge", headers=headers)
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 1

    search_resp = knowledge_client.post(
        "/api/v1/knowledge/search",
        json={"query": "HTTP 502 upstream health", "top_k": 3, "min_score": 0.05},
        headers=headers,
    )
    assert search_resp.status_code == 200
    assert search_resp.json()["total_hits"] >= 1

    answer_resp = knowledge_client.post(
        "/api/v1/knowledge/answer",
        json={"query": "HTTP 502 upstream health", "top_k": 3, "min_score": 0.05},
        headers=headers,
    )
    assert answer_resp.status_code == 200
    ans = answer_resp.json()
    assert ans["insufficient_context"] is False
    assert len(ans["citations"]) >= 1

    del_resp = knowledge_client.delete(f"/api/v1/knowledge/{doc['document_id']}", headers=headers)
    assert del_resp.status_code == 200
    assert knowledge_client.get("/api/v1/knowledge", headers=headers).json()["total"] == 0


def test_knowledge_upload_rejects_disallowed_file_type(knowledge_client: TestClient) -> None:
    headers = _analyst_headers(knowledge_client)
    resp = knowledge_client.post(
        "/api/v1/knowledge/upload",
        files={"file": ("script.sh", b"#!/bin/bash\necho hi", "text/plain")},
        headers=headers,
    )
    assert resp.status_code == 400
