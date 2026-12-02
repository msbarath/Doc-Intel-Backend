"""Pydantic contracts for Phase 6 research-gap synthesis."""

from __future__ import annotations

import uuid

from pydantic import BaseModel, ConfigDict, Field

from .query import CitationRead


class SynthesisRequest(BaseModel):
    """Synthesize themes, approaches, limitations, and gaps over documents."""

    model_config = ConfigDict(extra="forbid")

    document_ids: list[uuid.UUID] = Field(
        ..., min_length=2, max_length=5, description="Documents to synthesize."
    )
    max_items_per_section: int = Field(
        default=5, ge=1, le=20, description="Cap per output section."
    )


class ThemeRead(BaseModel):
    """A shared aspect with a cross-document summary."""

    model_config = ConfigDict(extra="forbid")

    label: str = Field(..., description="Theme label (section heading).")
    summary: str = Field(..., description="One-line cross-document summary.")
    document_count: int = Field(..., description="Documents covering the theme.")
    citations: list[CitationRead] = Field(..., description="Supporting evidence.")


class FindingRead(BaseModel):
    """A single approach, limitation, or gap statement with evidence."""

    model_config = ConfigDict(extra="forbid")

    statement: str = Field(..., description="Finding sentence.")
    kind: str = Field(..., description="approach|limitation|gap.")
    citations: list[CitationRead] = Field(..., description="Evidence (never empty).")


class SynthesisResponse(BaseModel):
    """Structured synthesis where every claim traces to cited chunks."""

    model_config = ConfigDict(extra="forbid")

    documents: list[uuid.UUID] = Field(..., description="Synthesized documents.")
    themes: list[ThemeRead] = Field(..., description="Shared aspects.")
    common_approaches: list[FindingRead] = Field(..., description="Shared methods.")
    limitations: list[FindingRead] = Field(..., description="Stated limitations.")
    gaps: list[FindingRead] = Field(..., description="Under-covered aspects.")
    citations: list[CitationRead] = Field(..., description="All evidence cards.")


__all__ = [
    "SynthesisRequest",
    "ThemeRead",
    "FindingRead",
    "SynthesisResponse",
]
