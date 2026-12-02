"""Pydantic contracts for Phase 5 knowledge-graph query and extraction."""

from __future__ import annotations

import uuid

from pydantic import BaseModel, ConfigDict, Field


class GraphExtractRequest(BaseModel):
    """Enqueue idempotent graph extraction for one owned document."""

    model_config = ConfigDict(extra="forbid")

    document_id: uuid.UUID = Field(..., description="Document to extract.")


class EntityRead(BaseModel):
    """A stored graph entity with provenance."""

    model_config = ConfigDict(from_attributes=True, extra="forbid")

    id: uuid.UUID = Field(..., description="Entity UUID.")
    document_id: uuid.UUID = Field(..., description="Source document.")
    name: str = Field(..., description="Entity surface form.")
    entity_type: str = Field(..., description="Heuristic type.")
    page_number: int | None = Field(default=None, description="First-seen page.")
    mention_count: int = Field(..., description="Mention frequency.")


class RelationRead(BaseModel):
    """A stored directed relation with evidence."""

    model_config = ConfigDict(extra="forbid")

    id: uuid.UUID = Field(..., description="Relationship UUID.")
    document_id: uuid.UUID = Field(..., description="Source document.")
    source_entity_id: uuid.UUID = Field(..., description="Source entity.")
    target_entity_id: uuid.UUID = Field(..., description="Target entity.")
    source_name: str = Field(..., description="Source surface form.")
    target_name: str = Field(..., description="Target surface form.")
    relation: str = Field(..., description="Verb label.")
    evidence: str = Field(..., description="Evidence sentence.")
    page_number: int | None = Field(default=None, description="Evidence page.")


class NeighborhoodNode(BaseModel):
    """A visualization node."""

    model_config = ConfigDict(extra="forbid")

    id: uuid.UUID = Field(..., description="Entity UUID.")
    name: str = Field(..., description="Label.")
    entity_type: str = Field(..., description="Type for styling.")


class NeighborhoodEdge(BaseModel):
    """A visualization edge."""

    model_config = ConfigDict(extra="forbid")

    source: uuid.UUID = Field(..., description="Source node id.")
    target: uuid.UUID = Field(..., description="Target node id.")
    relation: str = Field(..., description="Edge label.")


class NeighborhoodResponse(BaseModel):
    """Depth-bounded subgraph for frontend rendering."""

    model_config = ConfigDict(extra="forbid")

    nodes: list[NeighborhoodNode] = Field(..., description="Entities in scope.")
    edges: list[NeighborhoodEdge] = Field(..., description="Relations in scope.")


__all__ = [
    "GraphExtractRequest",
    "EntityRead",
    "RelationRead",
    "NeighborhoodNode",
    "NeighborhoodEdge",
    "NeighborhoodResponse",
]
