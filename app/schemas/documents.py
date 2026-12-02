"""Pydantic contracts for Phase 1 document ingestion."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class DocumentRead(BaseModel):
    """Single document metadata record."""

    model_config = ConfigDict(from_attributes=True, extra="forbid")

    id: uuid.UUID = Field(..., description="Document UUID.")
    filename: str = Field(..., description="Original filename.")
    content_type: str = Field(..., description="Detected MIME type.")
    size_bytes: int = Field(..., description="Object size in bytes.")
    sha256: str = Field(..., description="SHA-256 hex digest of the bytes.")
    status: str = Field(..., description="Ingestion status.")
    created_at: datetime = Field(..., description="Upload timestamp.")


class DocumentList(BaseModel):
    """Paginated document listing."""

    model_config = ConfigDict(extra="forbid")

    items: list[DocumentRead] = Field(..., description="Documents on this page.")
    total: int = Field(..., description="Total documents owned by the caller.")
    limit: int = Field(..., description="Page size.")
    offset: int = Field(..., description="Page offset.")


class PresignRequest(BaseModel):
    """Request a presigned S3 PUT for a huge file (browser uploads direct)."""

    model_config = ConfigDict(extra="forbid")

    filename: str = Field(..., min_length=1, max_length=255, description="Original filename.")
    content_type: str | None = Field(
        default=None, description="MIME type hint; server re-validates via magic bytes."
    )
    size_bytes: int = Field(..., ge=1, description="Declared object size in bytes.")


class PresignResponse(BaseModel):
    """Presigned upload ticket: PUT bytes to upload_url, then POST /complete."""

    model_config = ConfigDict(extra="forbid")

    key: str = Field(..., description="Reserved object key (pass to /complete).")
    upload_url: str = Field(..., description="Presigned S3 PUT URL (1h expiry).")
    method: str = Field(default="PUT", description="HTTP method for upload_url.")
    expires_in: int = Field(..., description="URL lifetime in seconds.")
    max_size_mb: int = Field(..., description="Server-enforced size cap in MB.")


class CompleteRequest(BaseModel):
    """Confirm a presigned upload finished; server verifies and creates the row."""

    model_config = ConfigDict(extra="forbid")

    key: str = Field(..., min_length=1, description="Reserved object key from /presign.")
    filename: str = Field(..., min_length=1, max_length=255, description="Original filename.")


__all__ = ["DocumentRead", "DocumentList", "PresignRequest", "PresignResponse", "CompleteRequest"]
