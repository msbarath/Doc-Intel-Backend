"""Document ingestion: magic-bytes validation, S3 storage, Postgres metadata."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import tempfile
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.exceptions import ConflictError, NotFoundError, ValidationError
from ..core.settings import Settings
from ..models.chunk import DocumentChunk
from ..models.document import Document
from ..models.user import User
from ..schemas.chunks import ChunkList, ChunkRead, DocumentStatusRead
from ..schemas.documents import DocumentList, DocumentRead
from .storage_service import build_object_key, ensure_bucket, put_bytes, put_file

logger = logging.getLogger(__name__)

_MAGIC_SIGNATURES: dict[str, list[bytes]] = {
    "pdf": [b"%PDF-"],
    "docx": [b"PK\x03\x04"],
    "png": [b"\x89PNG\r\n\x1a\n"],
    "jpg": [b"\xff\xd8\xff"],
    "jpeg": [b"\xff\xd8\xff"],
    "tiff": [b"II*\x00", b"MM\x00*"],
    "tif": [b"II*\x00", b"MM\x00*"],
}

_MIME_BY_EXTENSION: dict[str, str] = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "txt": "text/plain; charset=utf-8",
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "tiff": "image/tiff",
    "tif": "image/tiff",
}


def detect_extension(filename: str) -> str:
    """Return the lowercase extension without a leading dot (may be empty)."""
    name = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    if "." not in name:
        return ""
    return name.rsplit(".", 1)[-1].lower()


def validate_upload_bytes(settings: Settings, *, filename: str, data: bytes) -> tuple[str, str]:
    """Validate size, extension allow-list, and magic-bytes signature.

    Args:
        settings: Validated app settings (size/extension policy).
        filename: Original client filename.
        data: Raw file bytes.

    Returns:
        Tuple of (extension, content_type).

    Raises:
        ValidationError: If the file is empty, too large, has a
            disallowed extension, or fails magic-bytes verification.
    """
    if not data:
        raise ValidationError(message="Uploaded file is empty")
    max_bytes = settings.file_upload.max_upload_size_mb * 1024 * 1024
    if len(data) > max_bytes:
        raise ValidationError(
            message=f"File exceeds {settings.file_upload.max_upload_size_mb} MB limit"
        )
    ext = detect_extension(filename)
    if not ext or ext not in settings.file_upload.allowed_extensions:
        raise ValidationError(message=f"File extension '.{ext}' is not allowed")
    signatures = _MAGIC_SIGNATURES.get(ext, [])
    if signatures and not any(data.startswith(sig) for sig in signatures):
        raise ValidationError(message=f"File content does not match '.{ext}' signature")
    return ext, _MIME_BY_EXTENSION.get(ext, "application/octet-stream")


async def create_document(
    session: AsyncSession,
    settings: Settings,
    *,
    owner: User,
    filename: str,
    data: bytes,
) -> Document:
    """Validate, store bytes in S3, and persist the document row.

    S3 writes run in a worker thread to avoid blocking the event loop. If
    the DB flush fails after a successful upload, the orphan object is
    removed best-effort before re-raising.

    Returns:
        The persisted :class:`Document` (status ``uploaded``).
    """
    ext, content_type = validate_upload_bytes(settings, filename=filename, data=data)
    digest = hashlib.sha256(data).hexdigest()
    key = build_object_key(extension=ext)
    await asyncio.to_thread(ensure_bucket, settings)
    await asyncio.to_thread(put_bytes, settings, key=key, data=data, content_type=content_type)
    document = Document(
        owner_id=owner.id,
        filename=filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1][:255],
        content_type=content_type,
        size_bytes=len(data),
        s3_key=key,
        sha256=digest,
        status="uploaded",
    )
    session.add(document)
    try:
        await session.flush()
        await session.refresh(document)
    except IntegrityError as exc:
        # Unique-violation (e.g. duplicate s3_key): clean up the orphan
        # object, then report 409 instead of a generic 500.
        try:
            from .storage_service import delete_bytes

            await asyncio.to_thread(delete_bytes, settings, key=key)
        except Exception as cleanup_exc:
            logger.warning(
                "Orphan object cleanup failed after document create error",
                extra={"s3_key": key, "exc": str(cleanup_exc)},
            )
        raise ConflictError(message="Document could not be stored (conflict)") from exc
    except Exception as exc:
        # Best-effort orphan cleanup: DB row failed, remove uploaded bytes.
        try:
            from .storage_service import delete_bytes

            await asyncio.to_thread(delete_bytes, settings, key=key)
        except Exception as cleanup_exc:
            logger.warning(
                "Orphan object cleanup failed after document create error",
                extra={"s3_key": key, "exc": str(cleanup_exc)},
            )
        from ..core.exceptions import DependencyError

        raise DependencyError(message="Document metadata store unavailable") from exc
    return document


def validate_presign_request(
    settings: Settings, *, filename: str, size_bytes: int
) -> tuple[str, str]:
    """Validate extension + declared size for a presigned upload (no bytes yet).

    Args:
        settings: Validated app settings (size/extension policy).
        filename: Original client filename.
        size_bytes: Declared object size.

    Returns:
        Tuple of (extension, content_type).

    Raises:
        ValidationError: If extension disallowed or size exceeds the cap.
    """
    if size_bytes <= 0:
        raise ValidationError(message="Declared upload size must be positive")
    max_bytes = settings.file_upload.max_upload_size_mb * 1024 * 1024
    if size_bytes > max_bytes:
        raise ValidationError(
            message=f"File exceeds {settings.file_upload.max_upload_size_mb} MB limit"
        )
    ext = detect_extension(filename)
    if not ext or ext not in settings.file_upload.allowed_extensions:
        raise ValidationError(message=f"File extension '.{ext}' is not allowed")
    return ext, _MIME_BY_EXTENSION.get(ext, "application/octet-stream")


def check_magic_header(*, extension: str, header: bytes) -> None:
    """Validate leading bytes against the extension signature.

    Raises:
        ValidationError: If the header does not match or plain text contains NUL bytes.
    """
    if extension == "txt":
        if b"\x00" in header:
            raise ValidationError(message="File content does not match '.txt' plain-text format")
        return
    signatures = _MAGIC_SIGNATURES.get(extension, [])
    if signatures and not any(header.startswith(sig) for sig in signatures):
        raise ValidationError(message=f"File content does not match '.{extension}' signature")


async def create_document_from_path(
    session: AsyncSession,
    settings: Settings,
    *,
    owner: User,
    filename: str,
    path: str,
    size_bytes: int,
    header: bytes,
) -> Document:
    """Persist a document whose bytes already sit in a temp file (huge uploads).

    Streams to the object store (no RAM buffering), hashes incrementally from
    disk, validates magic from the header. The caller owns temp cleanup.

    Returns:
        The persisted :class:`Document` (status ``uploaded``).
    """
    ext = detect_extension(filename)
    if not ext or ext not in settings.file_upload.allowed_extensions:
        raise ValidationError(message=f"File extension '.{ext}' is not allowed")
    check_magic_header(extension=ext, header=header)
    content_type = _MIME_BY_EXTENSION.get(ext, "application/octet-stream")
    digest = await asyncio.to_thread(_hash_file_sha256, path)
    key = build_object_key(extension=ext)
    await asyncio.to_thread(ensure_bucket, settings)
    await asyncio.to_thread(put_file, settings, key=key, path=path, content_type=content_type)
    document = Document(
        owner_id=owner.id,
        filename=filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1][:255],
        content_type=content_type,
        size_bytes=size_bytes,
        s3_key=key,
        sha256=digest,
        status="uploaded",
    )
    session.add(document)
    try:
        await session.flush()
        await session.refresh(document)
    except IntegrityError as exc:
        try:
            from .storage_service import delete_bytes

            await asyncio.to_thread(delete_bytes, settings, key=key)
        except Exception as cleanup_exc:
            logger.warning(
                "Orphan object cleanup failed after document create error",
                extra={"s3_key": key, "exc": str(cleanup_exc)},
            )
        raise ConflictError(message="Document could not be stored (conflict)") from exc
    except Exception as exc:
        try:
            from .storage_service import delete_bytes

            await asyncio.to_thread(delete_bytes, settings, key=key)
        except Exception as cleanup_exc:
            logger.warning(
                "Orphan object cleanup failed after document create error",
                extra={"s3_key": key, "exc": str(cleanup_exc)},
            )
        from ..core.exceptions import DependencyError

        raise DependencyError(message="Document metadata store unavailable") from exc
    return document


def _hash_file_sha256(path: str) -> str:
    """Hash a file incrementally (1MB chunks) so huge files never fill RAM."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


async def stage_upload_to_temp(
    settings: Settings,
    reader: Callable[[int], Awaitable[bytes]],
    *,
    chunk_size: int = 1024 * 1024,
) -> tuple[str, int, bytes]:
    """Stream an upload body to a temp file under the app data dir.

    Args:
        settings: Validated app settings (size cap, data dir).
        reader: Async callable returning up to ``chunk_size`` bytes per call
            (e.g. ``UploadFile.read``); empty bytes signal EOF.
        chunk_size: Stream granularity in bytes.

    Returns:
        Tuple of (temp path, total size, first-64KB header for magic checks).

    Raises:
        ValidationError: If the body is empty or exceeds the size cap (413).
    """
    from ..db.session import standalone_data_dir

    try:
        tmpdir = standalone_data_dir(settings) / "tmp" / "uploads"
        tmpdir.mkdir(parents=True, exist_ok=True)
        tmp_dir = str(tmpdir)
    except Exception as exc:
        logger.warning("Upload staging dir unavailable; using system temp", extra={"exc": str(exc)})
        tmp_dir = tempfile.gettempdir()
    max_bytes = settings.file_upload.max_upload_size_mb * 1024 * 1024
    fd, tmp_path = tempfile.mkstemp(prefix="docint-upload-", dir=tmp_dir)
    size_bytes = 0
    header = b""
    try:
        with os.fdopen(fd, "wb") as tmp:
            while True:
                chunk = await reader(chunk_size)
                if not chunk:
                    break
                size_bytes += len(chunk)
                if size_bytes > max_bytes:
                    raise ValidationError(
                        message=f"File exceeds {settings.file_upload.max_upload_size_mb} MB limit",
                        code="payload_too_large",
                        http_status=413,
                    )
                if len(header) < 65536:
                    header = (header + chunk)[:65536]
                tmp.write(chunk)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    if size_bytes == 0:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise ValidationError(message="Uploaded file is empty")
    return tmp_path, size_bytes, header


async def store_streamed_upload(
    session: AsyncSession,
    settings: Settings,
    *,
    owner: User,
    filename: str,
    reader: Callable[[int], Awaitable[bytes]],
    declared_size: int | None = None,
) -> Document:
    """Persist a direct upload from a byte stream without RAM buffering.

    Stages the body to disk (enforcing the size cap while streaming),
    then validates magic bytes, hashes incrementally, stores the object,
    and persists metadata. The temp file is always removed.

    Args:
        session: Transaction-scoped async session (caller commits).
        settings: Validated app settings.
        owner: Owning user.
        filename: Original client filename.
        reader: Async chunk reader (see :func:`stage_upload_to_temp`).
        declared_size: Optional ``Content-Length`` for early rejection.

    Returns:
        The persisted :class:`Document` (status ``uploaded``).

    Raises:
        ValidationError: If empty, over cap, bad extension, or bad magic.
    """
    max_bytes = settings.file_upload.max_upload_size_mb * 1024 * 1024
    if declared_size is not None and declared_size > max_bytes:
        raise ValidationError(
            message=f"File exceeds {settings.file_upload.max_upload_size_mb} MB limit",
            code="payload_too_large",
            http_status=413,
        )
    tmp_path, size_bytes, header = await stage_upload_to_temp(settings, reader)
    try:
        return await create_document_from_path(
            session,
            settings,
            owner=owner,
            filename=filename,
            path=tmp_path,
            size_bytes=size_bytes,
            header=header,
        )
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


async def confirm_presigned_upload(
    session: AsyncSession,
    settings: Settings,
    *,
    owner: User,
    filename: str,
    key: str,
) -> Document:
    """Verify a presigned S3 object exists, validate it, and create the row.

    Checks key safety (must be documents/<hex>.<ext>), HEAD size vs cap,
    magic bytes via range GET, then streams the object to compute sha256
    (chunked, in a worker thread) before persisting. Real verification —
    never trusts client-declared size/hash.

    Raises:
        ValidationError: If key/extension/size/magic invalid.
        DependencyError: If the object is missing or stores fail.
    """
    import re

    if not re.fullmatch(r"documents/[0-9a-f]{32}\.[a-z0-9]+", key):
        raise ValidationError(message="Invalid upload key")
    ext = detect_extension(filename)
    if not ext or ext not in settings.file_upload.allowed_extensions:
        raise ValidationError(message=f"File extension '.{ext}' is not allowed")
    key_ext = key.rsplit(".", 1)[-1].lower()
    if key_ext != ext:
        # The reserved key's extension must match the completed filename:
        # presign() issued the key for one type, and swapping the filename
        # at complete time would mislabel stored bytes.
        raise ValidationError(message="Upload key does not match the filename type")
    from .storage_service import get_range, head_object

    head = await asyncio.to_thread(head_object, settings, key=key)
    size_raw: object = head.get("size_bytes", 0)
    size_bytes = int(str(size_raw) if not isinstance(size_raw, int) else size_raw)
    if size_bytes <= 0:
        raise ValidationError(message="Uploaded file is empty")
    max_bytes = settings.file_upload.max_upload_size_mb * 1024 * 1024
    if size_bytes > max_bytes:
        raise ValidationError(
            message=f"File exceeds {settings.file_upload.max_upload_size_mb} MB limit"
        )
    header = await asyncio.to_thread(get_range, settings, key=key, length=65536)
    check_magic_header(extension=ext, header=header)
    digest = await asyncio.to_thread(_hash_streaming_object, settings, key)
    content_type = _MIME_BY_EXTENSION.get(ext, "application/octet-stream")
    document = Document(
        owner_id=owner.id,
        filename=filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1][:255],
        content_type=content_type,
        size_bytes=size_bytes,
        s3_key=key,
        sha256=digest,
        status="uploaded",
    )
    session.add(document)
    try:
        await session.flush()
        await session.refresh(document)
    except IntegrityError as exc:
        raise ConflictError(message="Document could not be stored (conflict)") from exc
    except Exception as exc:
        from ..core.exceptions import DependencyError

        raise DependencyError(message="Document metadata store unavailable") from exc
    return document


def _hash_streaming_object(settings: Settings, key: str) -> str:
    """Stream an object from the store and hash it (huge-file safe)."""
    import hashlib as _hl

    h = _hl.sha256()
    if settings.app.standalone:
        from .storage_service import _local_path

        with open(_local_path(settings, key), "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    from ..db.session import get_s3_client

    obj = get_s3_client(settings).get_object(Bucket=settings.s3.bucket_name, Key=key)
    body = obj["Body"]
    read = body.read if hasattr(body, "read") else None
    if read is None:
        h.update(bytes(body))
        return h.hexdigest()
    # StreamingBody supports read(n); fall back to iter_chunks when present.
    iter_chunks = getattr(body, "iter_chunks", None)
    if callable(iter_chunks):
        chunks_obj: Any = iter_chunks(chunk_size=1024 * 1024)
        for chunk in chunks_obj:
            h.update(bytes(chunk))
    else:
        while True:
            chunk = body.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


async def list_documents(
    session: AsyncSession,
    *,
    owner_id: uuid.UUID,
    limit: int,
    offset: int,
    search: str | None = None,
    status: str | None = None,
    sort: str = "newest",
    file_type: str | None = None,
) -> DocumentList:
    """List the caller's documents with server-side search/filter/sort.

    Args:
        session: Transaction-scoped async session.
        owner_id: Only this user's documents are returned.
        limit: Page size (clamped to 1-100).
        offset: Page offset (floored at 0).
        search: Optional case-insensitive filename substring (max 200 chars;
            LIKE wildcards are escaped so the search is always literal).
        status: Optional exact status filter
            (uploaded/processing/ready/failed).
        sort: One of newest/oldest/name/size (defaults to newest).
        file_type: Optional type filter (pdf/docx/image/other, matched on
            the filename extension; image covers png/jpg/jpeg/tiff/tif).

    Raises:
        ValidationError: If status/sort/file_type values are unknown.
    """
    from sqlalchemy import or_ as _or

    from ..models.document import Document as _Document

    bounded_limit = max(1, min(limit, 100))
    bounded_offset = max(0, offset)
    allowed_statuses = {"uploaded", "processing", "ready", "failed"}
    if status is not None and status not in allowed_statuses:
        raise ValidationError(message=f"Unknown document status filter: {status!r}")
    sort_key = (sort or "newest").lower()
    orderings: dict[str, Any] = {
        "newest": _Document.created_at.desc(),
        "oldest": _Document.created_at.asc(),
        "name": _Document.filename.asc(),
        "size": _Document.size_bytes.desc(),
    }
    if sort_key not in orderings:
        raise ValidationError(message=f"Unknown document sort: {sort!r}")
    type_key = (file_type or "").strip().lower() or None
    type_extensions = {
        "pdf": ("pdf",),
        "docx": ("docx",),
        "txt": ("txt",),
        "image": ("png", "jpg", "jpeg", "tiff", "tif"),
        "other": (),
    }
    if file_type is not None and type_key not in type_extensions:
        raise ValidationError(message=f"Unknown document file_type filter: {file_type!r}")
    filters = [_Document.owner_id == owner_id]
    cleaned_search = (search or "").strip()[:200]
    if cleaned_search:
        escaped = cleaned_search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        filters.append(_Document.filename.ilike(f"%{escaped}%", escape="\\"))
    if status is not None:
        filters.append(_Document.status == status)
    if type_key == "other":
        known = [ext for group in ("pdf", "docx", "txt", "image") for ext in type_extensions[group]]
        filters.append(~_or(*[_Document.filename.ilike(f"%.{ext}", escape="\\") for ext in known]))
    elif type_key is not None:
        wanted = type_extensions[type_key]
        filters.append(_or(*[_Document.filename.ilike(f"%.{ext}", escape="\\") for ext in wanted]))
    total_result = await session.execute(
        select(func.count()).select_from(_Document).where(*filters)
    )
    total = int(total_result.scalar_one())
    rows = await session.execute(
        select(_Document)
        .where(*filters)
        .order_by(orderings[sort_key])
        .limit(bounded_limit)
        .offset(bounded_offset)
    )
    items = [DocumentRead.model_validate(doc) for doc in rows.scalars().all()]
    return DocumentList(items=items, total=total, limit=bounded_limit, offset=bounded_offset)


async def get_document(
    session: AsyncSession, *, owner_id: uuid.UUID, document_id: uuid.UUID
) -> Document | None:
    """Fetch a single document owned by the caller, or None."""
    result = await session.execute(
        select(Document).where(Document.id == document_id, Document.owner_id == owner_id)
    )
    return result.scalar_one_or_none()


async def get_document_status(
    session: AsyncSession, *, owner_id: uuid.UUID, document_id: uuid.UUID
) -> DocumentStatusRead:
    """Return processing status plus stored chunk count for an owned document.

    Raises:
        NotFoundError: If the document does not exist or is not owned.
    """
    document = await get_document(session, owner_id=owner_id, document_id=document_id)
    if document is None:
        raise NotFoundError(message="Document not found")
    total = await session.execute(
        select(func.count())
        .select_from(DocumentChunk)
        .where(DocumentChunk.document_id == document_id)
    )
    return DocumentStatusRead(
        document_id=document.id, status=document.status, chunk_count=int(total.scalar_one())
    )


async def list_document_chunks(
    session: AsyncSession,
    *,
    owner_id: uuid.UUID,
    document_id: uuid.UUID,
    limit: int,
    offset: int,
) -> ChunkList:
    """List stored chunks for an owned document in chunk_index order.

    Raises:
        NotFoundError: If the document does not exist or is not owned.
    """
    document = await get_document(session, owner_id=owner_id, document_id=document_id)
    if document is None:
        raise NotFoundError(message="Document not found")
    bounded_limit = max(1, min(limit, 100))
    bounded_offset = max(0, offset)
    total = await session.execute(
        select(func.count())
        .select_from(DocumentChunk)
        .where(DocumentChunk.document_id == document_id)
    )
    rows = await session.execute(
        select(DocumentChunk)
        .where(DocumentChunk.document_id == document_id)
        .order_by(DocumentChunk.chunk_index.asc())
        .limit(bounded_limit)
        .offset(bounded_offset)
    )
    items = [ChunkRead.model_validate(c) for c in rows.scalars().all()]
    return ChunkList(
        items=items, total=int(total.scalar_one()), limit=bounded_limit, offset=bounded_offset
    )


async def delete_document(
    session: AsyncSession,
    settings: Settings,
    *,
    owner_id: uuid.UUID,
    document_id: uuid.UUID,
    qdrant: Any = None,
) -> None:
    """Delete a document, its chunks, graph, vectors, and stored object.

    Removes the row (cascading to chunks, graph_entities, and
    graph_relationships in Postgres / SQLite with foreign keys enabled),
    then best-effort deletes the Qdrant points stamped with the document
    id and the underlying object-store bytes. Vector and object-store
    failures are logged but do not roll the database delete back — a
    stale vector row is harmless compared to leaving the user unable to
    delete a stuck upload.

    Raises:
        NotFoundError: If the document is unknown or not owned.
    """
    document = await get_document(session, owner_id=owner_id, document_id=document_id)
    if document is None:
        raise NotFoundError(message="Document not found")
    s3_key = document.s3_key
    document_id_value = document.id
    # Pull the exact Qdrant point IDs persisted at upsert time. These are
    # deterministic UUID strings (NOT the database chunk UUIDs, which are
    # unrelated random identifiers) — deleting by these values removes the
    # precise points we wrote. A payload-filter pass always follows as a
    # reconciliation fallback so legacy/partial points cannot leak.
    rows = await session.execute(
        select(DocumentChunk.qdrant_point_id).where(
            DocumentChunk.document_id == document_id_value,
            DocumentChunk.qdrant_point_id.is_not(None),
        )
    )
    point_ids = [str(r[0]) for r in rows.all() if r[0]]
    await session.delete(document)
    await session.commit()
    # After commit, clean up external resources best-effort.
    if qdrant is not None:
        from .vector_service import (
            collection_name,
            delete_document_points,
            delete_document_points_by_ids,
        )

        collection = collection_name(settings.qdrant.collection_prefix)
        if point_ids:
            try:
                delete_document_points_by_ids(
                    qdrant,
                    collection=collection,
                    point_ids=point_ids,
                )
            except Exception as exc:
                logger.warning(
                    "Qdrant targeted vector cleanup failed for deleted document",
                    extra={"document_id": str(document_id_value), "error": str(exc)},
                )
        # Reconciliation fallback: filter on the document id catches any
        # point the targeted pass missed (legacy hex spellings, partial
        # upserts, concurrent re-processing races). Idempotent when clean.
        try:
            delete_document_points(
                qdrant,
                collection=collection,
                document_id=document_id_value,
            )
        except Exception as exc:
            logger.warning(
                "Qdrant vector reconciliation failed for deleted document",
                extra={"document_id": str(document_id_value), "error": str(exc)},
            )
    try:
        from .storage_service import delete_bytes

        await asyncio.to_thread(delete_bytes, settings, key=s3_key)
    except Exception as exc:
        logger.warning(
            "Object-store cleanup failed for deleted document",
            extra={"document_id": str(document_id_value), "error": str(exc)},
        )


async def reconcile_orphaned_vectors(
    session: AsyncSession,
    settings: Settings,
    *,
    qdrant: Any,
    max_points: int = 10000,
) -> dict[str, int]:
    """Delete Qdrant points whose document rows no longer exist.

    Covers partial deletes (targeted ID pass succeeded but the filter pass
    failed, or vice versa) and points orphaned by out-of-band database
    restores. Scans at most ``max_points`` vectors per run, checks owning
    document rows in batches, and deletes orphan document ids via the
    payload-filter path. Best-effort per document id; failures are logged
    and counted, never fatal to the remaining ids.

    Args:
        session: Transaction-scoped async session for existence checks.
        settings: Validated app settings (collection prefix).
        qdrant: Shared Qdrant client (sync API).
        max_points: Upper bound of vectors scanned per invocation.

    Returns:
        Counts dict with ``scanned_points``, ``orphaned_documents``,
        and ``deleted_documents``.

    Raises:
        RuntimeError: If the vector backend itself is unreachable.
    """
    import asyncio as _asyncio

    from .vector_service import collection_name, delete_document_points

    collection = collection_name(settings.qdrant.collection_prefix)
    try:
        existing = {c.name for c in qdrant.get_collections().collections}
    except Exception as exc:
        raise RuntimeError(f"Qdrant unreachable: {exc}") from exc
    if collection not in existing:
        logger.info(
            "Vector reconciliation: collection missing, nothing to do",
            extra={"collection": collection},
        )
        return {"scanned_points": 0, "orphaned_documents": 0, "deleted_documents": 0}

    seen_doc_ids: set[str] = set()
    scanned = 0
    offset: Any = None
    while scanned < max_points:
        batch_limit = min(500, max_points - scanned)

        def _scroll(_limit: int = batch_limit, _offset: Any = offset) -> Any:
            return qdrant.scroll(
                collection_name=collection,
                limit=_limit,
                offset=_offset,
                with_payload=True,
            )

        try:
            result = await _asyncio.to_thread(_scroll)
        except Exception as exc:
            raise RuntimeError(f"Qdrant scroll failed: {exc}") from exc
        if isinstance(result, tuple) and len(result) == 2:
            points, offset = result
        else:  # pragma: no cover - client generation drift
            points = getattr(result, "points", [])
            offset = getattr(result, "next_page_offset", None)
        points = list(points or [])
        if not points:
            break
        for point in points:
            payload = getattr(point, "payload", None) or {}
            doc_id = payload.get("document_id")
            if doc_id:
                seen_doc_ids.add(str(doc_id))
            scanned += 1
        if offset is None:
            break

    orphaned = 0
    deleted = 0
    for doc_id in sorted(seen_doc_ids):
        try:
            parsed = uuid.UUID(doc_id)
        except (ValueError, TypeError):
            logger.warning(
                "Vector reconciliation: skipping non-UUID document id",
                extra={"document_id": doc_id},
            )
            continue
        exists = await session.execute(select(Document.id).where(Document.id == parsed))
        if exists.scalar_one_or_none() is not None:
            continue
        orphaned += 1
        try:
            delete_document_points(qdrant, collection=collection, document_id=parsed)
            deleted += 1
        except Exception as exc:
            logger.warning(
                "Vector reconciliation: orphan delete failed",
                extra={"document_id": doc_id, "error": str(exc)},
            )
    logger.warning(
        "Vector reconciliation complete",
        extra={
            "scanned_points": scanned,
            "orphaned_documents": orphaned,
            "deleted_documents": deleted,
        },
    )
    return {"scanned_points": scanned, "orphaned_documents": orphaned, "deleted_documents": deleted}


__all__ = [
    "detect_extension",
    "validate_upload_bytes",
    "validate_presign_request",
    "check_magic_header",
    "create_document",
    "create_document_from_path",
    "stage_upload_to_temp",
    "store_streamed_upload",
    "confirm_presigned_upload",
    "list_documents",
    "get_document",
    "get_document_status",
    "list_document_chunks",
    "delete_document",
    "reconcile_orphaned_vectors",
]
