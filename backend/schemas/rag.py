"""Pydantic schemas for RAG ingestion, vector retrieval, citations, and grounded answers."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DocumentSection(BaseModel):
    """Extracted text segment from a PDF page, Markdown section, or TXT file."""

    page_or_section: str
    text: str


class DocumentChunk(BaseModel):
    """Chunk ready to embed and store in ChromaDB."""

    chunk_id: str
    document_id: str
    document_name: str
    document_type: Literal["pdf", "txt", "md"]
    page_or_section: str
    chunk_index: int
    upload_timestamp: str
    text: str


class KnowledgeDocumentResponse(BaseModel):
    """Database representation of an ingested knowledge document."""

    model_config = ConfigDict(from_attributes=True)

    document_id: str
    document_name: str
    document_type: str
    upload_timestamp: datetime
    processing_status: str
    chunk_count: int = 0


class KnowledgeDocumentListResponse(BaseModel):
    """List of knowledge documents."""

    items: list[KnowledgeDocumentResponse]
    total: int


class KnowledgeSearchRequest(BaseModel):
    """Semantic search request against the RAG vector store."""

    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=0.15, ge=0.0, le=1.0)
    document_type: Literal["pdf", "txt", "md"] | None = None
    document_name: str | None = None
    document_id: str | None = None


class KnowledgeSearchHit(BaseModel):
    """Single retrieved chunk with similarity score and source metadata."""

    chunk_id: str
    document_id: str
    document_name: str
    document_type: str
    page_or_section: str
    score: float = Field(ge=0.0, le=1.0)
    text: str
    injection_flagged: bool = False


class KnowledgeSearchResponse(BaseModel):
    """Response returned by semantic knowledge search."""

    query: str
    hits: list[KnowledgeSearchHit]
    total_hits: int


class Citation(BaseModel):
    """Validated source citation pointing to an actually retrieved chunk."""

    chunk_id: str
    document_name: str
    page_or_section: str


class GroundedRAGAnswer(BaseModel):
    """Structured answer strictly separating retrieved facts from AI hypotheses."""

    insufficient_context: bool = False
    answer_summary: str = Field(..., min_length=1)
    retrieved_facts: list[str] = Field(default_factory=list)
    ai_hypotheses: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    dropped_unverified_citations: int = 0
