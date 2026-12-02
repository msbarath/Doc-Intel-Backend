"""Documents router: upload, list, status, chunks, process, get, delete."""

from __future__ import annotations

import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, File, Query, Request, Response, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from ...core.dependencies import get_current_user
from ...core.exceptions import DependencyError, NotFoundError
from ...core.rate_limit import limiter, upload_limit
from ...core.settings import Settings, get_settings_cached
from ...db.session import get_db, get_qdrant_client
from ...models.user import User
from ...schemas.chunks import ChunkList, DocumentStatusRead
from ...schemas.documents import (
    CompleteRequest,
    DocumentList,
    DocumentRead,
    PresignRequest,
    PresignResponse,
)
from ...services.document_service import (
    confirm_presigned_upload,
    delete_document,
    get_document,
    list_documents,
    store_streamed_upload,
    validate_presign_request,
)
from ...services.document_service import get_document_status as svc_get_document_status
from ...services.document_service import list_document_chunks as svc_list_document_chunks
from ...workers.celery_app import enqueue_task_detached
from .common import meta_response

logger = logging.getLogger(__name__)

documents_router = APIRouter(tags=["Documents"])


@documents_router.post(
    "",
    response_model=DocumentRead,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a document",
)
@limiter.limit(upload_limit)
async def upload_document(
    request: Request,
    response: Response,
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_cached)],
    file: Annotated[UploadFile, File(description="File to ingest")],
) -> DocumentRead:
    """Stream to disk (no RAM buffering), validate, store, persist metadata.

    The body streams straight to a temp file under the app data dir with
    the size cap enforced while streaming, so multi-GB uploads never OOM
    the API. For the most scalable huge-file path use POST
    /documents/presign (browser PUTs direct to S3).
    """
    try:
        declared = request.headers.get("content-length")
        declared_size = int(declared) if declared and declared.isdigit() else None
        document = await store_streamed_upload(
            session,
            settings,
            owner=current,
            filename=file.filename or "upload.bin",
            reader=file.read,
            declared_size=declared_size,
        )
    finally:
        try:
            await file.close()
        except Exception as exc:
            logger.debug("Upload file close failed", extra={"exc": str(exc)})
    # Commit BEFORE enqueueing: the detached background worker reads the row
    # on its own connection, so it must be visible now. get_db's
    # post-handler commit would be too late (and becomes a harmless no-op).
    await session.commit()
    try:
        enqueue_task_detached("app.workers.tasks.process_document", [str(document.id)])
    except Exception as exc:
        logger.warning(
            "Processing enqueue failed; document stays 'uploaded'",
            extra={"document_id": str(document.id)},
            exc_info=exc,
        )
    logger.info(
        "documents.upload",
        extra={
            "user_id": str(current.id),
            "document_id": str(document.id),
            "size_bytes": document.size_bytes,
        },
    )
    return DocumentRead.model_validate(document)


@documents_router.post(
    "/presign",
    response_model=PresignResponse,
    summary="Reserve a presigned S3 upload for a huge file",
)
@limiter.limit(upload_limit)
async def presign_upload(
    request: Request,
    response: Response,
    current: Annotated[User, Depends(get_current_user)],
    settings: Annotated[Settings, Depends(get_settings_cached)],
    payload: PresignRequest,
) -> PresignResponse:
    """Validate extension/size, reserve a key, return a presigned PUT URL.

    Flow: client PUTs bytes direct to ``upload_url`` (SSE-S3 enforced),
    then POSTs /documents/complete. The API never proxies huge bytes.
    Standalone (filesystem) has no S3: returns 503, use direct upload.
    """
    import asyncio as _asyncio

    from ...services.storage_service import build_object_key, ensure_bucket, presign_put

    _ = request
    _ = current
    ext, content_type = validate_presign_request(
        settings, filename=payload.filename, size_bytes=payload.size_bytes
    )
    await _asyncio.to_thread(ensure_bucket, settings)
    key = build_object_key(extension=ext)
    # Reserve the key with a zero-byte marker? No — S3 presign needs no object
    # yet; complete() HEAD-verifies after the client PUT. Key randomness
    # (uuid4 hex) makes guessing infeasible within the expiry window, and
    # complete() binds the object to the completing user after re-validating
    # extension/size/magic server-side (never trusting client claims).
    # Only the declared content type rides along, and only to sign the PUT.
    expires_in = settings.file_upload.presigned_url_expires_seconds
    url: str = await _asyncio.to_thread(
        presign_put,
        settings,
        key=key,
        content_type=payload.content_type or content_type,
        expires_in=expires_in,
    )
    return PresignResponse(
        key=key,
        upload_url=url,
        method="PUT",
        expires_in=expires_in,
        max_size_mb=settings.file_upload.max_upload_size_mb,
    )


@documents_router.post(
    "/complete",
    response_model=DocumentRead,
    status_code=status.HTTP_201_CREATED,
    summary="Confirm a presigned upload and create the document",
)
@limiter.limit(upload_limit)
async def complete_upload(
    request: Request,
    response: Response,
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_cached)],
    payload: CompleteRequest,
) -> DocumentRead:
    """HEAD-verify the S3 object, magic-check via range GET, hash, persist."""
    _ = request
    document = await confirm_presigned_upload(
        session, settings, owner=current, filename=payload.filename, key=payload.key
    )
    await session.commit()
    try:
        enqueue_task_detached("app.workers.tasks.process_document", [str(document.id)])
    except Exception as exc:
        logger.warning(
            "Processing enqueue failed; document stays 'uploaded'",
            extra={"document_id": str(document.id)},
            exc_info=exc,
        )
    logger.info(
        "documents.presign_complete",
        extra={
            "user_id": str(current.id),
            "document_id": str(document.id),
            "size_bytes": document.size_bytes,
        },
    )
    return DocumentRead.model_validate(document)


@documents_router.get("", response_model=DocumentList, summary="List my documents")
async def list_my_documents(
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    search: Annotated[str | None, Query(max_length=200)] = None,
    status: Annotated[str | None, Query(pattern="^(uploaded|processing|ready|failed)$")] = None,
    sort: Annotated[str, Query(pattern="^(newest|oldest|name|size)$")] = "newest",
    file_type: Annotated[str | None, Query(pattern="^(pdf|docx|txt|image|other)$")] = None,
) -> DocumentList:
    """List the caller's documents with server-side search/filter/sort."""
    return await list_documents(
        session,
        owner_id=current.id,
        limit=limit,
        offset=offset,
        search=search,
        status=status,
        sort=sort,
        file_type=file_type,
    )


@documents_router.get("/meta", summary="Documents router metadata")
async def documents_meta() -> dict[str, str]:
    """Router metadata endpoint."""
    return meta_response("documents")


@documents_router.get(
    "/{document_id}/status", response_model=DocumentStatusRead, summary="Processing status"
)
async def get_document_status(
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
    document_id: uuid.UUID,
) -> DocumentStatusRead:
    """Return processing status plus stored chunk count for an owned document."""
    return await svc_get_document_status(session, owner_id=current.id, document_id=document_id)


@documents_router.get(
    "/{document_id}/chunks", response_model=ChunkList, summary="List document chunks"
)
async def list_document_chunks(
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
    document_id: uuid.UUID,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ChunkList:
    """List stored chunks for an owned document in chunk_index order."""
    return await svc_list_document_chunks(
        session, owner_id=current.id, document_id=document_id, limit=limit, offset=offset
    )


@documents_router.get(
    "/{document_id}/export",
    summary="Export extracted document text",
)
async def export_document_text(
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
    document_id: uuid.UUID,
) -> Response:
    """Export all extracted chunks of an owned document as a plain-text file."""
    import re as _re

    document = await get_document(session, owner_id=current.id, document_id=document_id)
    if document is None:
        raise NotFoundError(message="Document not found")
    parts: list[str] = [f"# {document.filename}\n"]
    offset = 0
    while True:
        chunk_list = await svc_list_document_chunks(
            session, owner_id=current.id, document_id=document_id, limit=100, offset=offset
        )
        for chunk in chunk_list.items:
            header_bits: list[str] = []
            if chunk.page_number is not None:
                header_bits.append(f"Page {chunk.page_number}")
            if chunk.section:
                header_bits.append(chunk.section)
            if header_bits:
                parts.append(f"\n## {' — '.join(header_bits)}\n")
            parts.append(chunk.text.strip())
        offset += len(chunk_list.items)
        if not chunk_list.items or offset >= chunk_list.total:
            break
    body = "\n\n".join(parts).strip() + "\n"
    safe_stem = (
        _re.sub(r"[^A-Za-z0-9._-]+", "_", document.filename.rsplit(".", 1)[0])[:80] or "document"
    )
    return Response(
        content=body,
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe_stem}.txt"'},
    )


@documents_router.post(
    "/{document_id}/process", status_code=status.HTTP_202_ACCEPTED, summary="Process document"
)
async def trigger_processing(
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
    document_id: uuid.UUID,
) -> dict[str, str]:
    """Enqueue idempotent processing; returns the Celery job ID."""
    document = await get_document(session, owner_id=current.id, document_id=document_id)
    if document is None:
        raise NotFoundError(message="Document not found")
    try:
        job = enqueue_task_detached("app.workers.tasks.process_document", [str(document.id)])
        return {"job_id": str(job.id)}
    except Exception as exc:
        raise DependencyError(message="Processing queue is unavailable") from exc


@documents_router.get("/{document_id}", response_model=DocumentRead, summary="Get a document")
async def get_my_document(
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
    document_id: uuid.UUID,
) -> DocumentRead:
    """Fetch a single owned document or raise 404."""
    document = await get_document(session, owner_id=current.id, document_id=document_id)
    if document is None:
        raise NotFoundError(message="Document not found")
    return DocumentRead.model_validate(document)


@documents_router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document",
)
async def delete_my_document(
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_cached)],
    document_id: uuid.UUID,
) -> Response:
    """Delete a document, its chunks, graph, vectors, and stored bytes.

    Cascades through the database (chunks, graph_entities,
    graph_relationships), drops the Qdrant points stamped with the
    document id, and removes the underlying object-store file. The
    cleanup of the external stores is best-effort — the database row
    is the source of truth, so a vector/object-store failure is logged
    but does not roll the user-visible delete back.
    """
    await delete_document(
        session,
        settings,
        owner_id=current.id,
        document_id=document_id,
        qdrant=get_qdrant_client(settings),
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


__all__ = ["documents_router"]
