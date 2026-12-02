"""Pydantic contracts for Phase 4 comparison tables and version diffs."""

from __future__ import annotations

import uuid

from pydantic import BaseModel, ConfigDict, Field

from .query import CitationRead


class CompareRequest(BaseModel):
    """Structured comparison over 2-5 owned documents."""

    model_config = ConfigDict(extra="forbid")

    document_ids: list[uuid.UUID] = Field(
        ..., min_length=2, max_length=5, description="Documents to compare."
    )
    max_chars_per_cell: int = Field(
        default=400, ge=50, le=2000, description="Excerpt cap per table cell."
    )


class CompareDoc(BaseModel):
    """Compared document header."""

    model_config = ConfigDict(extra="forbid")

    id: uuid.UUID = Field(..., description="Document UUID.")
    filename: str = Field(..., description="Original filename.")


class CompareCell(BaseModel):
    """One aspect cell for one document (empty excerpt when absent)."""

    model_config = ConfigDict(extra="forbid")

    document_id: uuid.UUID = Field(..., description="Owning document.")
    excerpt: str = Field(..., description="Leading excerpt, '' when aspect absent.")
    chunk_id: uuid.UUID | None = Field(default=None, description="Source chunk.")
    page_number: int | None = Field(default=None, description="Source page.")
    section: str | None = Field(default=None, description="Section heading.")


class CompareRow(BaseModel):
    """One aspect row across all compared documents."""

    model_config = ConfigDict(extra="forbid")

    aspect: str = Field(..., description="Aspect label (section heading).")
    cells: list[CompareCell] = Field(..., description="One cell per document.")


class CompareResponse(BaseModel):
    """Structured comparison table with evidence citations."""

    model_config = ConfigDict(extra="forbid")

    documents: list[CompareDoc] = Field(..., description="Compared documents.")
    rows: list[CompareRow] = Field(..., description="Aspect rows.")
    citations: list[CitationRead] = Field(..., description="Cell evidence.")


class DiffRequest(BaseModel):
    """Clause-level diff between two document versions."""

    model_config = ConfigDict(extra="forbid")

    old_document_id: uuid.UUID = Field(..., description="Baseline document.")
    new_document_id: uuid.UUID = Field(..., description="Revised document.")


class DiffClause(BaseModel):
    """An added or removed sentence with provenance."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., description="Clause text.")
    page_number: int | None = Field(default=None, description="Source page.")
    section: str | None = Field(default=None, description="Section heading.")


class DiffModified(BaseModel):
    """A replaced clause pair with both provenances."""

    model_config = ConfigDict(extra="forbid")

    old_text: str = Field(..., description="Baseline wording.")
    new_text: str = Field(..., description="Revised wording.")
    old_page: int | None = Field(default=None, description="Baseline page.")
    new_page: int | None = Field(default=None, description="Revised page.")


class DiffResponse(BaseModel):
    """Structured added/removed/modified clause lists with citations."""

    model_config = ConfigDict(extra="forbid")

    added: list[DiffClause] = Field(..., description="Sentences only in new.")
    removed: list[DiffClause] = Field(..., description="Sentences only in old.")
    modified: list[DiffModified] = Field(..., description="Replaced pairs.")
    citations: list[CitationRead] = Field(..., description="Clause evidence.")


__all__ = [
    "CompareRequest",
    "CompareDoc",
    "CompareCell",
    "CompareRow",
    "CompareResponse",
    "DiffRequest",
    "DiffClause",
    "DiffModified",
    "DiffResponse",
]
