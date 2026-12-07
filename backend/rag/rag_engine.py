"""RAG engine: document ingestion, update/delete sync, retrieval, and citation-validated Q&A."""

import logging
import uuid
from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.database.models import KnowledgeDocument
from backend.llm.base import LLMProvider
from backend.llm.prompts import build_rag_answer_prompt
from backend.rag.chunker import chunk_sections
from backend.rag.loader import extract_sections, validate_document_upload
from backend.rag.security import validate_citations
from backend.rag.vector_store import ChromaVectorStore
from backend.schemas.rag import (
    GroundedRAGAnswer,
    KnowledgeDocumentListResponse,
    KnowledgeDocumentResponse,
    KnowledgeSearchRequest,
    KnowledgeSearchResponse,
)

logger = logging.getLogger(__name__)


class RAGEngine:
    """Coordinates SQL metadata, ChromaDB vectors, and grounded answer generation."""

    def __init__(self, vector_store: ChromaVectorStore) -> None:
        self._store = vector_store

    def ingest_document(
        self,
        *,
        db: Session,
        filename: str,
        content: bytes,
        document_id: str | None = None,
    ) -> KnowledgeDocumentResponse:
        """Validate, extract, chunk, embed, and store a document (supports create or update)."""
        safe_name, doc_type = validate_document_upload(filename, content)
        sections = extract_sections(content, doc_type)
        now = datetime.now(timezone.utc)

        existing: KnowledgeDocument | None = None
        if document_id:
            existing = db.scalar(
                select(KnowledgeDocument).where(KnowledgeDocument.document_id == document_id)
            )
        else:
            existing = db.scalar(
                select(KnowledgeDocument).where(KnowledgeDocument.document_name == safe_name)
            )

        target_id = existing.document_id if existing else (document_id or str(uuid.uuid4()))
        chunks = chunk_sections(
            document_id=target_id,
            document_name=safe_name,
            document_type=doc_type,
            sections=sections,
            upload_timestamp=now,
        )

        # If updating an existing document, purge stale vectors first so deleted sections don't linger
        if existing is not None:
            self._store.delete_by_document_id(target_id)

        self._store.upsert_chunks(chunks)

        if existing is not None:
            existing.document_name = safe_name
            existing.document_type = doc_type
            existing.upload_timestamp = now
            existing.processing_status = "indexed"
            existing.chunk_count = len(chunks)
            doc_row = existing
        else:
            doc_row = KnowledgeDocument(
                document_id=target_id,
                document_name=safe_name,
                document_type=doc_type,
                upload_timestamp=now,
                processing_status="indexed",
                chunk_count=len(chunks),
            )
            db.add(doc_row)

        try:
            db.commit()
            db.refresh(doc_row)
        except Exception:
            db.rollback()
            logger.exception("Failed to commit KnowledgeDocument metadata; rolling back vectors")
            self._store.delete_by_document_id(target_id)
            raise

        logger.info(
            "Ingested document_id=%s name=%s type=%s chunks=%d",
            doc_row.document_id,
            doc_row.document_name,
            doc_row.document_type,
            doc_row.chunk_count,
        )
        return KnowledgeDocumentResponse.model_validate(doc_row)

    def list_documents(self, db: Session) -> KnowledgeDocumentListResponse:
        total = db.scalar(select(func.count()).select_from(KnowledgeDocument)) or 0
        rows = db.scalars(
            select(KnowledgeDocument).order_by(KnowledgeDocument.upload_timestamp.desc())
        ).all()
        return KnowledgeDocumentListResponse(
            items=[KnowledgeDocumentResponse.model_validate(r) for r in rows],
            total=total,
        )

    def delete_document(self, db: Session, document_id: str) -> bool:
        """Delete document metadata and remove all associated vectors from ChromaDB."""
        doc = db.scalar(
            select(KnowledgeDocument).where(KnowledgeDocument.document_id == document_id)
        )
        if doc is None:
            return False

        self._store.delete_by_document_id(document_id)
        try:
            db.delete(doc)
            db.commit()
        except Exception:
            db.rollback()
            logger.exception("Failed to delete KnowledgeDocument %s", document_id)
            raise
        logger.info("Deleted knowledge document_id=%s and its vectors", document_id)
        return True

    def search(self, request: KnowledgeSearchRequest) -> KnowledgeSearchResponse:
        hits = self._store.search(
            request.query,
            top_k=request.top_k,
            min_score=request.min_score,
            document_type=request.document_type,
            document_name=request.document_name,
            document_id=request.document_id,
        )
        return KnowledgeSearchResponse(
            query=request.query,
            hits=hits,
            total_hits=len(hits),
        )

    def answer_query(
        self,
        *,
        query: str,
        llm_provider: LLMProvider,
        top_k: int = 4,
        min_score: float = 0.15,
        document_type: str | None = None,
    ) -> GroundedRAGAnswer:
        """Retrieve relevant chunks and generate a citation-verified answer."""
        hits = self._store.search(
            query,
            top_k=top_k,
            min_score=min_score,
            document_type=document_type,
        )
        if not hits:
            return GroundedRAGAnswer(
                insufficient_context=True,
                answer_summary=(
                    "No relevant information was found in the uploaded knowledge base for this query."
                ),
                retrieved_facts=[],
                ai_hypotheses=[],
                citations=[],
            )

        sys_prompt, usr_prompt = build_rag_answer_prompt(
            query=query,
            hits=hits,
            response_model=GroundedRAGAnswer,
        )
        raw_answer, _ = llm_provider.generate_structured_with_usage(
            prompt=usr_prompt,
            response_model=GroundedRAGAnswer,
            system_prompt=sys_prompt,
            retrieved_hits=hits,
            query=query,
        )
        return validate_citations(raw_answer, hits)
