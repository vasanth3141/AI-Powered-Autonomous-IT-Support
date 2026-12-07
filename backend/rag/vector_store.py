"""Persistent ChromaDB vector store wrapper with metadata filtering and delete-sync."""

from pathlib import Path
from typing import Any

import chromadb

from backend.rag.embeddings import EmbeddingProvider
from backend.rag.security import detect_prompt_injection
from backend.schemas.rag import DocumentChunk, KnowledgeSearchHit


class ChromaVectorStore:
    """Manages persistent ChromaDB storage and cosine-similarity search."""

    def __init__(
        self,
        persist_dir: str,
        embedder: EmbeddingProvider,
        collection_name: str = "knowledge_base",
    ) -> None:
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._embedder = embedder
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Embed and upsert document chunks with provenance metadata."""
        if not chunks:
            return 0

        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        embeddings = self._embedder.embed_texts(documents)
        metadatas: list[dict[str, Any]] = [
            {
                "document_id": c.document_id,
                "document_name": c.document_name,
                "document_type": c.document_type,
                "page_or_section": c.page_or_section,
                "chunk_index": c.chunk_index,
                "upload_timestamp": c.upload_timestamp,
            }
            for c in chunks
        ]
        self._collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(chunks)

    def delete_by_document_id(self, document_id: str) -> None:
        """Remove all stored vectors belonging to a document_id."""
        self._collection.delete(where={"document_id": document_id})

    def count(self) -> int:
        """Return total number of stored vector chunks."""
        return int(self._collection.count())

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        min_score: float = 0.15,
        document_type: str | None = None,
        document_name: str | None = None,
        document_id: str | None = None,
    ) -> list[KnowledgeSearchHit]:
        """Semantic search returning hits above min_score with optional metadata filters."""
        total = self.count()
        if total == 0:
            return []

        clauses: list[dict[str, Any]] = []
        if document_type:
            clauses.append({"document_type": document_type})
        if document_name:
            clauses.append({"document_name": document_name})
        if document_id:
            clauses.append({"document_id": document_id})

        where: dict[str, Any] | None = None
        if len(clauses) == 1:
            where = clauses[0]
        elif len(clauses) > 1:
            where = {"$and": clauses}

        query_embedding = self._embedder.embed_query(query)
        n_results = min(top_k, total)
        raw = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        hits: list[KnowledgeSearchHit] = []
        for chunk_id, text, meta, dist in zip(ids, docs, metas, dists):
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            if similarity < min_score:
                continue
            hits.append(
                KnowledgeSearchHit(
                    chunk_id=str(chunk_id),
                    document_id=str(meta.get("document_id", "")),
                    document_name=str(meta.get("document_name", "")),
                    document_type=str(meta.get("document_type", "")),
                    page_or_section=str(meta.get("page_or_section", "")),
                    score=round(similarity, 4),
                    text=str(text),
                    injection_flagged=detect_prompt_injection(str(text)),
                )
            )
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits
