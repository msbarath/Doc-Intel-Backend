"""Pydantic contracts for server-side workspace activity history."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ActivityKind = Literal["question", "upload", "comparison", "synthesis", "graph"]


class ActivityCreate(BaseModel):
    """Record one workspace action for the authenticated user."""

    model_config = ConfigDict(extra="forbid")

    kind: ActivityKind = Field(..., description="Action family.")
    title: str = Field(..., min_length=1, max_length=500, description="Short label.")
    detail: str = Field(default="", max_length=2000, description="Supporting detail.")


class ActivityRead(BaseModel):
    """One stored activity event."""

    model_config = ConfigDict(from_attributes=True, extra="forbid")

    id: uuid.UUID = Field(..., description="Event UUID.")
    kind: str = Field(..., description="Action family.")
    title: str = Field(..., description="Short label.")
    detail: str = Field(..., description="Supporting detail.")
    created_at: datetime = Field(..., description="Recording timestamp (UTC).")


class ActivityList(BaseModel):
    """Newest-first activity page with the total count."""

    model_config = ConfigDict(extra="forbid")

    items: list[ActivityRead] = Field(..., description="Events, newest first.")
    total: int = Field(..., description="Total events matching the filter.")


__all__ = ["ActivityCreate", "ActivityKind", "ActivityList", "ActivityRead"]
