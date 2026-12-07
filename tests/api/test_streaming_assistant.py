"""Tests for SSE streaming responses in Assistant API and GeminiProvider."""

import json
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from backend.api.routes import get_rag_engine
from backend.database.session import build_engine, get_db, get_session_factory, init_db
from backend.llm.base import LLMRateLimitError
from backend.llm.gemini_provider import GeminiProvider
from backend.main import app
from backend.rag.embeddings import DeterministicMockEmbedder
from backend.rag.rag_engine import RAGEngine
from backend.rag.vector_store import ChromaVectorStore


def _parse_sse_events(body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    cur_event = "message"
    for line in body.splitlines():
        if not line.strip():
            continue
        if line.startswith("event:"):
            cur_event = line.removeprefix("event:").strip()
        elif line.startswith("data:"):
            events.append((cur_event, json.loads(line.removeprefix("data:").strip())))
    return events


@pytest.fixture()
def stream_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    db_file = tmp_path / "stream.db"
    test_engine = build_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(test_engine)
    TestingSessionLocal = sessionmaker(
        bind=test_engine, autocommit=False, autoflush=False, class_=Session
    )
    store = ChromaVectorStore(
        persist_dir=str(tmp_path / "chroma_stream"),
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


def test_assistant_sse_stream_requires_auth(stream_client: TestClient) -> None:
    resp = stream_client.post("/api/v1/assistant/chat/stream", json={"message": "hello"})
    assert resp.status_code == 401


def test_assistant_sse_stream_returns_metadata_tokens_and_done(stream_client: TestClient) -> None:
    tok = stream_client.post(
        "/api/v1/auth/login", json={"username": "analyst", "password": "DevPass123!"}
    ).json()["access_token"]
    headers = {"Authorization": f"Bearer {tok}"}

    # 1. Empty knowledge base -> insufficient_context metadata + honest streamed fallback
    empty_resp = stream_client.post(
        "/api/v1/assistant/chat/stream",
        json={"message": "How to check MySQL port 3306?"},
        headers=headers,
    )
    assert empty_resp.status_code == 200
    assert empty_resp.headers["content-type"].startswith("text/event-stream")
    empty_events = _parse_sse_events(empty_resp.text)
    assert empty_events[0][0] == "metadata"
    assert empty_events[0][1]["insufficient_context"] is True
    assert empty_events[-1][0] == "done"

    # 2. Upload runbook and verify grounded citations + multi-token stream
    up = stream_client.post(
        "/api/v1/knowledge/upload",
        files={"file": ("mysql_runbook.md", b"# MySQL\nVerify port 3306 with ss -tlnp.", "text/markdown")},
        headers=headers,
    )
    assert up.status_code == 201

    ok_resp = stream_client.post(
        "/api/v1/assistant/chat/stream",
        json={"message": "Verify MySQL port 3306"},
        headers=headers,
    )
    assert ok_resp.status_code == 200
    events = _parse_sse_events(ok_resp.text)
    assert events[0][0] == "metadata"
    assert events[0][1]["insufficient_context"] is False
    assert len(events[0][1]["citations"]) >= 1
    token_deltas = [p["delta"] for ev, p in events if ev == "token"]
    assert len(token_deltas) >= 5
    full_text = "".join(token_deltas)
    assert "mysql_runbook.md" in full_text
    assert events[-1] == ("done", {"status": "completed"})


def test_gemini_provider_stream_text_and_secret_scrubbing() -> None:
    class _FakeModels:
        def __init__(self, chunks_or_exc: Any) -> None:
            self._item = chunks_or_exc

        def generate_content_stream(self, **_kwargs: Any):
            if isinstance(self._item, Exception):
                raise self._item
            for c in self._item:
                yield c

    class _FakeClient:
        def __init__(self, item: Any) -> None:
            self.models = _FakeModels(item)

    secret = "AIzaSySecretStreamKey123456"
    provider = GeminiProvider(
        api_key=secret,
        client=_FakeClient([SimpleNamespace(text="Hello "), SimpleNamespace(text="SRE")]),
    )
    assert "".join(provider.stream_text("hi")) == "Hello SRE"

    err_provider = GeminiProvider(
        api_key=secret,
        client=_FakeClient(RuntimeError(f"429 quota exceeded with key {secret}")),
    )
    with pytest.raises(LLMRateLimitError) as exc_info:
        list(err_provider.stream_text("hi"))
    assert secret not in str(exc_info.value)
