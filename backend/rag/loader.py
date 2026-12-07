"""Safe document extraction for PDF, TXT, and Markdown files."""

import io
import os
import re
from pathlib import Path
from typing import Literal

from pypdf import PdfReader

from backend.schemas.rag import DocumentSection

ALLOWED_EXTENSIONS: dict[str, Literal["pdf", "txt", "md"]] = {
    ".pdf": "pdf",
    ".txt": "txt",
    ".md": "md",
}

MAX_DOCUMENT_BYTES = 10 * 1024 * 1024  # 10 MB limit


class DocumentValidationError(ValueError):
    """Raised when an uploaded document violates type, size, or filename rules."""


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    base = os.path.basename(filename.strip().replace("\\", "/"))
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    if not cleaned or cleaned in {".", ".."}:
        raise DocumentValidationError("Invalid document filename.")
    return cleaned[:200]


def validate_document_upload(filename: str, content: bytes) -> tuple[str, Literal["pdf", "txt", "md"]]:
    """Validate filename extension and byte size; return (safe_name, doc_type)."""
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise DocumentValidationError(
            f"Unsupported file type '{ext}'. Allowed types: .pdf, .txt, .md"
        )
    if not content:
        raise DocumentValidationError("Uploaded document is empty.")
    if len(content) > MAX_DOCUMENT_BYTES:
        raise DocumentValidationError(
            f"Document exceeds maximum allowed size of {MAX_DOCUMENT_BYTES // (1024 * 1024)} MB."
        )
    return safe_name, ALLOWED_EXTENSIONS[ext]


def extract_sections(content: bytes, doc_type: Literal["pdf", "txt", "md"]) -> list[DocumentSection]:
    """Extract text grouped by page (PDF) or heading/section (MD/TXT)."""
    if doc_type == "pdf":
        return _extract_pdf(content)
    text = content.decode("utf-8", errors="replace")
    if doc_type == "md":
        return _extract_markdown(text)
    return _extract_plain_text(text)


def _extract_pdf(content: bytes) -> list[DocumentSection]:
    try:
        reader = PdfReader(io.BytesIO(content))
    except Exception as exc:
        raise DocumentValidationError(f"Invalid or corrupted PDF file: {exc}") from exc

    sections: list[DocumentSection] = []
    for page_num, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            sections.append(DocumentSection(page_or_section=f"page {page_num}", text=extracted))
    if not sections:
        raise DocumentValidationError("PDF contains no extractable text.")
    return sections


def _extract_markdown(text: str) -> list[DocumentSection]:
    sections: list[DocumentSection] = []
    current_heading = "section: introduction"
    buffer: list[str] = []

    for line in text.splitlines():
        heading_match = re.match(r"^(#{1,4})\s+(.+)$", line.strip())
        if heading_match:
            if buffer:
                body = "\n".join(buffer).strip()
                if body:
                    sections.append(DocumentSection(page_or_section=current_heading, text=body))
                buffer = []
            current_heading = f"section: {heading_match.group(2).strip()[:120]}"
        buffer.append(line)

    if buffer:
        body = "\n".join(buffer).strip()
        if body:
            sections.append(DocumentSection(page_or_section=current_heading, text=body))

    if not sections:
        raise DocumentValidationError("Markdown document contains no text.")
    return sections


def _extract_plain_text(text: str) -> list[DocumentSection]:
    cleaned = text.strip()
    if not cleaned:
        raise DocumentValidationError("Text document contains no text.")
    return [DocumentSection(page_or_section="section: body", text=cleaned)]
