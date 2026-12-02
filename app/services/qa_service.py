"""Grounded question answering: retrieve -> rerank -> answer with citations.

Honesty rule: when retrieval finds nothing (or nothing above the evidence
threshold), the service returns the fixed refusal WITHOUT calling the LLM,
so out-of-scope questions can never hallucinate an answer. When evidence
exists but no LLM is configured, it fails loudly instead of mocking.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from ..core.exceptions import DependencyError, ValidationError
from ..core.settings import Settings
from ..llm.provider import LLMMessage, LLMProvider
from ..rag.citations import build_citations, format_context
from ..rag.embeddings import EmbeddingsProvider
from ..rag.prompts import NOT_FOUND_ANSWER, SYSTEM_PROMPT, user_prompt
from ..rag.reranker import rerank
from ..rag.retriever import retrieve_chunks
from ..schemas.query import CitationRead, QueryResponse

logger = logging.getLogger(__name__)

NOT_FOUND_THRESHOLD = 0.2


def _refusal(model: str = "none") -> QueryResponse:
    """Build the honest not-found response."""
    return QueryResponse(answer=NOT_FOUND_ANSWER, citations=[], confidence=0.0, model=model)


async def answer_question(
    session: AsyncSession,
    qdrant: Any,
    embeddings: EmbeddingsProvider,
    settings: Settings,
    llm: LLMProvider | None,
    *,
    owner_id: uuid.UUID,
    question: str,
    document_ids: list[uuid.UUID] | None = None,
    top_k: int = 8,
    top_n: int = 4,
) -> QueryResponse:
    """Answer a question strictly from the caller's document evidence.

    Raises:
        ValidationError: If the question is blank.
        DependencyError: If retrieval/embedding fails, or evidence exists
            but no LLM provider is configured.
    """
    if not question.strip():
        raise ValidationError(message="Question must be non-empty")
    try:
        candidates = await retrieve_chunks(
            session,
            qdrant,
            embeddings,
            settings,
            owner_id=owner_id,
            question=question,
            document_ids=document_ids,
            top_k=top_k,
        )
    except ValueError as exc:
        raise ValidationError(message=f"Invalid retrieval input: {exc}") from exc
    except RuntimeError as exc:
        raise DependencyError(message=f"Retrieval failed: {exc}") from exc
    except Exception as exc:
        raise DependencyError(message=f"Retrieval failed: {exc}") from exc
    ranked = rerank(question, candidates, top_n=top_n)
    if not ranked or ranked[0].rerank_score < NOT_FOUND_THRESHOLD:
        return _refusal()
    if llm is None:
        raise DependencyError(message="LLM provider is not configured")
    context = format_context(ranked)
    try:
        result = await asyncio.to_thread(
            llm.complete,
            system=SYSTEM_PROMPT,
            messages=[
                LLMMessage(role="user", content=user_prompt(question=question, context=context))
            ],
            max_tokens=settings.llm.max_tokens,
        )
    except RuntimeError as exc:
        raise DependencyError(message=f"Answer generation failed: {exc}") from exc
    except Exception as exc:
        raise DependencyError(message=f"Answer generation failed: {exc}") from exc

    answer_text = result.text.strip() or NOT_FOUND_ANSWER
    model_name = result.model or llm.model_name
    if answer_text == NOT_FOUND_ANSWER or NOT_FOUND_ANSWER in answer_text:
        return _refusal(model=model_name)

    # Citations cover EVERY chunk sent to the model: build_citations defaults
    # to 6, but top_n may reach 20 — uncited [7..20] references would be
    # unverifiable. Cap at the ranked length instead.
    citations = [
        CitationRead(
            chunk_id=c.chunk_id,
            document_id=c.document_id,
            page_number=c.page_number,
            section=c.section,
            quote=c.quote,
        )
        for c in build_citations(ranked, max_citations=max(1, min(len(ranked), 20)))
    ]
    confidence = round(max(0.0, min(1.0, sum(r.rerank_score for r in ranked) / len(ranked))), 2)
    return QueryResponse(
        answer=answer_text,
        citations=citations,
        confidence=confidence,
        model=model_name,
    )


__all__ = ["NOT_FOUND_THRESHOLD", "answer_question"]
