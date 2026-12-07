"""CLI script to ingest all runbooks from data/knowledge_base into DB + ChromaDB."""

from pathlib import Path

from backend.database.session import SessionLocal, init_db
from backend.rag.embeddings import get_embedding_provider
from backend.rag.rag_engine import RAGEngine
from backend.rag.vector_store import ChromaVectorStore
from config.settings import get_settings


def main() -> None:
    settings = get_settings()
    init_db()
    store = ChromaVectorStore(
        persist_dir=settings.chroma_persist_dir,
        embedder=get_embedding_provider(settings),
    )
    rag = RAGEngine(vector_store=store)
    kb_dir = Path("data/knowledge_base")

    with SessionLocal() as db:
        for file_path in sorted(kb_dir.iterdir()):
            if file_path.suffix.lower() in {".pdf", ".txt", ".md"}:
                doc = rag.ingest_document(
                    db=db,
                    filename=file_path.name,
                    content=file_path.read_bytes(),
                )
                print(f"Indexed {doc.document_name} ({doc.chunk_count} chunks) -> {doc.document_id}")


if __name__ == "__main__":
    main()
