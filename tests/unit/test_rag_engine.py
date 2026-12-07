"""Unit tests for RAG loader, chunker, ChromaVectorStore, and RAGEngine."""

from pathlib import Path

from sqlalchemy.orm import Session, sessionmaker

from backend.database.session import build_engine, init_db
from backend.llm.mock_provider import MockLLMProvider
from backend.rag.embeddings import DeterministicMockEmbedder
from backend.rag.loader import extract_sections
from backend.rag.rag_engine import RAGEngine
from backend.rag.vector_store import ChromaVectorStore
from backend.schemas.rag import KnowledgeSearchRequest


def _make_minimal_pdf(text: str) -> bytes:
    """Construct a valid single-page PDF containing extractable ASCII text."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        ),
        f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
        + stream
        + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    header = b"%PDF-1.4\n"
    offsets: list[int] = []
    body = bytearray(header)
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)
    xref_pos = len(body)
    body.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets:
        body.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    body.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return bytes(body)


def _make_rag_and_session(tmp_path: Path) -> tuple[RAGEngine, Session]:
    db_path = tmp_path / "rag_test.db"
    engine = build_engine(f"sqlite:///{db_path.as_posix()}")
    init_db(engine)
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, class_=Session)
    store = ChromaVectorStore(
        persist_dir=str(tmp_path / "chroma"),
        embedder=DeterministicMockEmbedder(),
    )
    return RAGEngine(vector_store=store), SessionLocal()


def test_pdf_extraction_works_for_real_pdf() -> None:
    pdf_bytes = _make_minimal_pdf("MySQL connection refused on port 3306")
    sections = extract_sections(pdf_bytes, "pdf")
    assert len(sections) == 1
    assert sections[0].page_or_section == "page 1"
    assert "MySQL connection refused" in sections[0].text


def test_rag_ingest_update_search_and_delete_removes_vectors(tmp_path: Path) -> None:
    rag, db = _make_rag_and_session(tmp_path)
    try:
        doc_v1 = rag.ingest_document(
            db=db,
            filename="mysql_runbook.md",
            content=b"# MySQL Recovery\nCheck port 3306 with ss -tlnp and inspect error logs.",
        )
        assert doc_v1.chunk_count >= 1
        assert rag._store.count() == doc_v1.chunk_count

        # Update same document replaces vectors cleanly
        doc_v2 = rag.ingest_document(
            db=db,
            filename="mysql_runbook.md",
            content=b"# MySQL Updated\nCheck pg_isready or systemctl status mysql before restarting.",
            document_id=doc_v1.document_id,
        )
        assert doc_v2.document_id == doc_v1.document_id
        assert rag._store.count() == doc_v2.chunk_count

        # Search finds relevant hit and filters by document_type
        res = rag.search(
            KnowledgeSearchRequest(query="systemctl status mysql", top_k=3, min_score=0.05, document_type="md")
        )
        assert res.total_hits >= 1
        assert res.hits[0].document_name == "mysql_runbook.md"

        # Delete removes both SQL row and ChromaDB vectors
        assert rag.delete_document(db, doc_v1.document_id) is True
        assert rag._store.count() == 0
        assert rag.list_documents(db).total == 0
    finally:
        db.close()


def test_rag_answer_reports_insufficient_context_when_empty(tmp_path: Path) -> None:
    rag, db = _make_rag_and_session(tmp_path)
    db.close()
    answer = rag.answer_query(
        query="How do I configure BGP routing on Juniper?",
        llm_provider=MockLLMProvider(),
    )
    assert answer.insufficient_context is True
    assert answer.citations == []


def test_rag_answer_separates_facts_hypotheses_and_cites_sources(tmp_path: Path) -> None:
    rag, db = _make_rag_and_session(tmp_path)
    try:
        rag.ingest_document(
            db=db,
            filename="oom_guide.txt",
            content=b"Check dmesg -T | grep -i oom and switch large exports to streaming.",
        )
        answer = rag.answer_query(
            query="How should we diagnose OOM and large exports?",
            llm_provider=MockLLMProvider(),
            min_score=0.05,
        )
        assert answer.insufficient_context is False
        assert len(answer.retrieved_facts) >= 1
        assert len(answer.ai_hypotheses) >= 1
        assert len(answer.citations) >= 1
        assert answer.citations[0].document_name == "oom_guide.txt"
    finally:
        db.close()
