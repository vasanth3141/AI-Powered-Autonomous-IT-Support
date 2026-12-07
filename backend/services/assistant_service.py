"""Grounded AI assistant chat service (batch + SSE streaming)."""

import json
import logging
from collections.abc import Iterator

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from backend.database.models import Incident
from backend.llm.base import LLMProvider, LLMProviderError
from backend.llm.prompts import build_rag_streaming_prompt
from backend.rag.rag_engine import RAGEngine
from backend.schemas.job import AssistantChatRequest, AssistantChatResponse
from backend.schemas.rag import Citation

logger = logging.getLogger(__name__)


def _build_effective_query(db: Session, request: AssistantChatRequest) -> str:
    effective_query = request.message.strip()
    if request.incident_id:
        incident = db.scalar(
            select(Incident)
            .options(selectinload(Incident.analyses))
            .where(Incident.incident_id == request.incident_id)
        )
        if incident is not None:
            latest = incident.analyses[0] if incident.analyses else None
            rca_hint = latest.suspected_root_cause if latest else ""
            effective_query = (
                f"{effective_query}\n"
                f"Context: category={incident.category}, severity={incident.severity}, "
                f"hypothesis={rca_hint}"
            )
    return effective_query


def _format_sse(event: str, payload: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


def chat_with_assistant(
    *,
    db: Session,
    request: AssistantChatRequest,
    llm_provider: LLMProvider,
    rag_engine: RAGEngine,
) -> AssistantChatResponse:
    """Answer an operator question grounded in RAG runbooks and optional incident context."""
    effective_query = _build_effective_query(db, request)
    rag_answer = rag_engine.answer_query(
        query=effective_query,
        llm_provider=llm_provider,
        top_k=request.top_k,
        min_score=0.05,
    )

    return AssistantChatResponse(
        answer=rag_answer.answer_summary,
        retrieved_facts=rag_answer.retrieved_facts,
        ai_hypotheses=rag_answer.ai_hypotheses,
        citations=rag_answer.citations,
        insufficient_context=rag_answer.insufficient_context,
        incident_id=request.incident_id,
    )


def stream_assistant_chat(
    *,
    db: Session,
    request: AssistantChatRequest,
    llm_provider: LLMProvider,
    rag_engine: RAGEngine,
) -> Iterator[str]:
    """Yield SSE events (metadata -> token deltas -> done) for grounded streaming answers."""
    effective_query = _build_effective_query(db, request)
    hits = rag_engine._store.search(effective_query, top_k=request.top_k, min_score=0.05)

    citations = [
        Citation(
            chunk_id=h.chunk_id,
            document_name=h.document_name,
            page_or_section=h.page_or_section,
        ).model_dump()
        for h in hits
    ]
    retrieved_facts = [
        f"[{h.document_name} - {h.page_or_section}] {h.text.strip().splitlines()[0][:200]}"
        for h in hits[:3]
    ]

    yield _format_sse(
        "metadata",
        {
            "incident_id": request.incident_id,
            "insufficient_context": len(hits) == 0,
            "citations": citations,
            "retrieved_facts": retrieved_facts,
        },
    )

    if not hits:
        msg = "No relevant information was found in the uploaded knowledge base for this query."
        for idx, word in enumerate(msg.split(" ")):
            yield _format_sse("token", {"delta": word if idx == 0 else f" {word}"})
        yield _format_sse("done", {"status": "completed"})
        return

    sys_prompt, usr_prompt = build_rag_streaming_prompt(query=effective_query, hits=hits)
    try:
        for delta in llm_provider.stream_text(
            prompt=usr_prompt,
            system_prompt=sys_prompt,
            retrieved_hits=hits,
            query=effective_query,
        ):
            yield _format_sse("token", {"delta": delta})
        yield _format_sse("done", {"status": "completed"})
    except LLMProviderError as exc:
        logger.warning("Assistant stream failed: %s", exc)
        yield _format_sse("error", {"detail": str(exc)})
