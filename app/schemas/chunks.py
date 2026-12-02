"""Pydantic contracts for Phase 2 chunks and processing status."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class ChunkRead(BaseModel):
    """A single stored chunk with provenance."""

    model_config = ConfigDict(from_attributes=True, extra="forbid")

    id: uuid.UUID = Field(..., description="Chunk UUID.")
    chunk_index: int = Field(..., description="Dense ordering index.")
    page_number: int | None = Field(default=None, description="Source page.")
    section: str | None = Field(default=None, description="Detected section heading.")
    text: str = Field(..., description="Chunk text.")
    token_count: int = Field(..., description="Estimated token count.")
    created_at: datetime = Field(..., description="Chunk creation timestamp.")


class ChunkList(BaseModel):
    """Paginated chunk listing for a document."""

    model_config = ConfigDict(extra="forbid")

    items: list[ChunkRead] = Field(..., description="Chunks on this page.")
    total: int = Field(..., description="Total chunks for the document.")
    limit: int = Field(..., description="Page size.")
    offset: int = Field(..., description="Page offset.")


class DocumentStatusRead(BaseModel):
    """Processing status for a document."""

    model_config = ConfigDict(extra="forbid")

    document_id: uuid.UUID = Field(..., description="Document UUID.")
    status: str = Field(..., description="uploaded|processing|ready|failed.")
    chunk_count: int = Field(..., description="Stored chunk rows.")


__all__ = ["ChunkRead", "ChunkList", "DocumentStatusRead"]
