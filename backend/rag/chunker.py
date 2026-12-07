"""Recursive overlap text chunker preserving page/section provenance."""

from datetime import datetime, timezone
from typing import Literal

from backend.schemas.rag import DocumentChunk, DocumentSection


def split_text_with_overlap(
    text: str,
    *,
    chunk_size: int = 700,
    chunk_overlap: int = 100,
) -> list[str]:
    """Split text into bounded chunks preferring paragraph, line, then word boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    step_floor = max(1, chunk_size - chunk_overlap)
    chunks: list[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(length, start + chunk_size)
        if end < length:
            # Prefer paragraph, newline, or space boundary within the second half of the window
            window = cleaned[start:end]
            split_idx = max(
                window.rfind("\n\n"),
                window.rfind("\n"),
                window.rfind(". "),
                window.rfind(" "),
            )
            if split_idx > chunk_size // 3:
                end = start + split_idx + 1

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break
        start = max(start + step_floor, end - chunk_overlap)

    return chunks


def chunk_sections(
    *,
    document_id: str,
    document_name: str,
    document_type: Literal["pdf", "txt", "md"],
    sections: list[DocumentSection],
    upload_timestamp: datetime | None = None,
    chunk_size: int = 700,
    chunk_overlap: int = 100,
) -> list[DocumentChunk]:
    """Convert extracted document sections into metadata-rich DocumentChunk objects."""
    ts_str = (upload_timestamp or datetime.now(timezone.utc)).isoformat()
    chunks: list[DocumentChunk] = []
    chunk_idx = 0

    for section in sections:
        pieces = split_text_with_overlap(
            section.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for piece in pieces:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{document_id}::chunk_{chunk_idx}",
                    document_id=document_id,
                    document_name=document_name,
                    document_type=document_type,
                    page_or_section=section.page_or_section,
                    chunk_index=chunk_idx,
                    upload_timestamp=ts_str,
                    text=piece,
                )
            )
            chunk_idx += 1

    return chunks
