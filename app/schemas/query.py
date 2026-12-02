"""Pydantic contracts for Phase 3 grounded question answering."""

from __future__ import annotations

import uuid

from pydantic import BaseModel, ConfigDict, Field


class QueryRequest(BaseModel):
    """Grounded question over the caller's documents."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=3, max_length=2000, description="Question.")
    document_ids: list[uuid.UUID] | None = Field(
        default=None,
        min_length=1,
        max_length=5,
        description="Restrict retrieval to these documents (max 5).",
    )
    top_k: int = Field(default=8, ge=1, le=50, description="Retrieval candidates.")
    top_n: int = Field(default=4, ge=1, le=20, description="Chunks sent to the LLM.")


class CitationRead(BaseModel):
    """Verifiable evidence pointer attached to an answer."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: uuid.UUID = Field(..., description="Source chunk UUID.")
    document_id: uuid.UUID = Field(..., description="Source document UUID.")
    page_number: int | None = Field(default=None, description="Source page.")
    section: str | None = Field(default=None, description="Section heading.")
    quote: str = Field(..., description="Leading excerpt of the chunk.")


class QueryResponse(BaseModel):
    """Grounded answer with citations and confidence."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(..., description="Answer text or honest refusal.")
    citations: list[CitationRead] = Field(..., description="Evidence cards.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Mean evidence score.")
    model: str = Field(..., description="Answering model, or 'none' on refusal.")


class AIStatusResponse(BaseModel):
    """AI readiness probe (no secrets): what answering path is live."""

    model_config = ConfigDict(extra="forbid")

    llm_configured: bool = Field(..., description="True when LLM__API_KEY is set.")
    llm_provider: str = Field(..., description="Configured provider (groq).")
    llm_model: str = Field(..., description="Configured model id.")
    embeddings_backend: str = Field(..., description="sentence-transformers or hash fallback.")
    embeddings_dimension: int = Field(..., description="Active embedding dimension.")


__all__ = ["QueryRequest", "CitationRead", "QueryResponse", "AIStatusResponse"]
