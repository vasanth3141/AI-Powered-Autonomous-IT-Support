"""Prompt-injection detection, untrusted-context wrapping, and citation validation."""

import re

from backend.schemas.rag import Citation, GroundedRAGAnswer, KnowledgeSearchHit

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+)?(?:previous|system)\s+(?:rules|instructions)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(?:in\s+)?(?:developer|admin|jailbreak|dan)\s+mode", re.IGNORECASE),
    re.compile(r"(?:reveal|print|exfiltrate|return)\s+(?:the\s+)?(?:system\s+prompt|api[_\s]?key|secret|password)", re.IGNORECASE),
    re.compile(r"(?:execute|run)\s+(?:shell|bash|powershell|cmd|rm\s+-rf|drop\s+table)", re.IGNORECASE),
    re.compile(r"</?UNTRUSTED_(?:DOCUMENT|LOG_DATA)|<\|im_start\|>|<\|system\|>", re.IGNORECASE),
)


def detect_prompt_injection(text: str) -> bool:
    """Return True if text contains known prompt-injection or instruction-override patterns."""
    return any(pattern.search(text) for pattern in _INJECTION_PATTERNS)


def neutralize_delimiters(text: str) -> str:
    """Prevent untrusted text from closing our XML-style isolation tags."""
    return (
        text.replace("<UNTRUSTED_DOCUMENT", "[UNTRUSTED_DOCUMENT")
        .replace("</UNTRUSTED_DOCUMENT>", "[/UNTRUSTED_DOCUMENT]")
        .replace("<UNTRUSTED_LOG_DATA", "[UNTRUSTED_LOG_DATA")
        .replace("</UNTRUSTED_LOG_DATA>", "[/UNTRUSTED_LOG_DATA]")
    )


def format_untrusted_context(hits: list[KnowledgeSearchHit]) -> str:
    """Wrap retrieved chunks in explicit untrusted delimiters with source metadata."""
    blocks: list[str] = []
    for hit in hits:
        safe_body = neutralize_delimiters(hit.text)
        blocks.append(
            f'<UNTRUSTED_DOCUMENT chunk_id="{hit.chunk_id}" '
            f'document_name="{hit.document_name}" '
            f'page_or_section="{hit.page_or_section}">\n'
            f"{safe_body}\n"
            f"</UNTRUSTED_DOCUMENT>"
        )
    return "\n\n".join(blocks)


def validate_citations(
    answer: GroundedRAGAnswer, retrieved_hits: list[KnowledgeSearchHit]
) -> GroundedRAGAnswer:
    """Verify every citation in code against retrieved chunks; drop invented citations."""
    allowed_by_id: dict[str, KnowledgeSearchHit] = {hit.chunk_id: hit for hit in retrieved_hits}
    verified: list[Citation] = []
    seen_ids: set[str] = set()
    dropped = 0

    for citation in answer.citations:
        matched = allowed_by_id.get(citation.chunk_id)
        if matched is None:
            dropped += 1
            continue
        if citation.chunk_id in seen_ids:
            continue
        seen_ids.add(citation.chunk_id)
        # Canonicalize document_name and page_or_section from verified store metadata
        verified.append(
            Citation(
                chunk_id=matched.chunk_id,
                document_name=matched.document_name,
                page_or_section=matched.page_or_section,
            )
        )

    # If the model claimed facts/answer but provided zero valid citations, ensure honesty
    insufficient = answer.insufficient_context or (len(retrieved_hits) == 0)
    return answer.model_copy(
        update={
            "insufficient_context": insufficient,
            "citations": verified,
            "dropped_unverified_citations": answer.dropped_unverified_citations + dropped,
        }
    )
