"""Idempotent CLI script to seed knowledge base runbooks and sample incidents."""

from pathlib import Path

from sqlalchemy import func, select

from backend.database.models import Incident
from backend.database.session import SessionLocal, init_db
from backend.llm.factory import get_llm_provider
from backend.rag.embeddings import get_embedding_provider
from backend.rag.rag_engine import RAGEngine
from backend.rag.vector_store import ChromaVectorStore
from backend.schemas.incident import AnalyzeIncidentRequest
from backend.services.audit_service import record_audit_event
from backend.services.incident_service import analyze_and_store_incident
from config.settings import get_settings


def main() -> None:
    settings = get_settings()
    init_db()
    store = ChromaVectorStore(
        persist_dir=settings.chroma_persist_dir,
        embedder=get_embedding_provider(settings),
    )
    rag = RAGEngine(vector_store=store)
    llm = get_llm_provider(settings)

    with SessionLocal() as db:
        kb_dir = Path("data/knowledge_base")
        for doc_path in sorted(kb_dir.iterdir()):
            if doc_path.suffix.lower() in {".pdf", ".txt", ".md"}:
                rag.ingest_document(db=db, filename=doc_path.name, content=doc_path.read_bytes())

        existing_count = db.scalar(select(func.count()).select_from(Incident)) or 0
        if existing_count > 0:
            print(f"Database already has {existing_count} incident(s); skipping sample incident seed.")
            return

        logs_dir = Path("data/sample_logs")
        for log_path in sorted(logs_dir.glob("*.log"))[:5]:
            res = analyze_and_store_incident(
                request=AnalyzeIncidentRequest(
                    raw_logs=log_path.read_text(encoding="utf-8"),
                    source=log_path.stem,
                ),
                db=db,
                llm_provider=llm,
                rag_engine=rag,
            )
            print(f"Seeded incident {res.incident_id[:8]} ({res.category}, {res.severity})")

        record_audit_event(
            db,
            who="seed_database",
            what="db.seed",
            outcome="success",
            details="Seeded initial knowledge documents and sample incidents",
        )


if __name__ == "__main__":
    main()
