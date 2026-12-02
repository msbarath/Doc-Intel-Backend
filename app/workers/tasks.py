"""Celery tasks for Phase 2 document processing (idempotent, retry-safe)."""

from __future__ import annotations

import asyncio
import logging
import uuid

from sqlalchemy import delete, func, select

from .celery_app import IdempotentTask, get_celery_app

logger = logging.getLogger(__name__)

try:
    celery_app = get_celery_app()
except SystemExit:
    # Import-time safety for environments without configured settings
    # (tests, linters, API image type checks). The worker entrypoint always
    # has env configured, so production binds the real Redis-backed app.
    from celery import Celery

    logger.warning("Celery settings unavailable; using fallback app for task registration")
    celery_app = Celery("docint_workers", broker="memory://", task_cls=IdempotentTask)


async def _process_async(document_id: uuid.UUID) -> dict[str, object]:
    """Run the full extract->chunk->embed->store pipeline for one document.

    Idempotent: existing chunks for the document are replaced (delete +
    re-insert) and Qdrant point IDs are deterministic, so re-runs never
    duplicate side effects. Status moves uploaded/failed -> processing ->
    ready (or failed with the error logged loudly). The fine-grained
    ``processing_status``/timestamps mirror ``status`` so both columns stay
    consistent. Commits retry transient SQLite lock contention explicitly
    instead of relying on sleeps.
    """
    from datetime import UTC, datetime

    from app.core.settings import get_settings
    from app.db.session import commit_with_retry, get_qdrant_client, init_db_session_factory
    from app.models.chunk import DocumentChunk
    from app.models.document import Document
    from app.rag.embeddings import EmbeddingsProvider, HashEmbeddings
    from app.services.processing_service import build_process_plan
    from app.services.storage_service import get_bytes
    from app.services.vector_service import (
        collection_name,
        ensure_collection,
        upsert_points,
    )

    settings = get_settings()
    factory = init_db_session_factory(settings)
    owner_id: uuid.UUID | None = None
    async with factory() as session:
        result = await session.execute(select(Document).where(Document.id == document_id))
        document = result.scalar_one_or_none()
        if document is None:
            logger.error(
                "Processing requested for unknown document",
                extra={"document_id": str(document_id)},
            )
            return {"ok": False, "error": "document_not_found"}
        if document.status == "ready":
            count = await session.execute(
                select(func.count())
                .select_from(DocumentChunk)
                .where(DocumentChunk.document_id == document_id)
            )
            if int(count.scalar_one()) > 0:
                logger.info(
                    "Document already processed; skipping",
                    extra={"document_id": str(document_id)},
                )
                return {"ok": True, "skipped": True}
        document.status = "processing"
        document.processing_status = "extracting"
        document.processing_started_at = datetime.now(UTC)
        document.processing_error = None
        await session.flush()
        try:
            data = await asyncio.to_thread(get_bytes, settings, key=document.s3_key)
            embeddings: EmbeddingsProvider
            try:
                from app.rag.embeddings import SentenceTransformerEmbeddings

                embeddings = SentenceTransformerEmbeddings()
                _ = embeddings.dimension
            except Exception as exc:
                logger.warning(
                    "sentence-transformers unavailable; falling back to HashEmbeddings",
                    extra={"error": str(exc)},
                )
                embeddings = HashEmbeddings()
            plan = build_process_plan(
                document_id=document.id,
                owner_id=document.owner_id,
                filename=document.filename,
                data=data,
                embeddings=embeddings,
            )
            point_by_index: dict[int, str] = {}
            for point in plan.points:
                payload = point.get("payload")
                if isinstance(payload, dict):
                    idx = payload.get("chunk_index")
                    pid = point.get("id")
                    if isinstance(idx, int) and isinstance(pid, str):
                        point_by_index[idx] = pid
            missing = [r.chunk_index for r in plan.chunks if r.chunk_index not in point_by_index]
            if missing:
                raise ValueError(f"Missing Qdrant point IDs for chunk indexes: {missing}")
            await session.execute(
                delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
            for record in plan.chunks:
                point_id = point_by_index[record.chunk_index]
                session.add(
                    DocumentChunk(
                        document_id=document.id,
                        chunk_index=record.chunk_index,
                        page_number=record.page_number,
                        section=record.section,
                        text=record.text,
                        token_count=record.token_count,
                        qdrant_point_id=point_id,
                    )
                )
            await session.flush()
            qdrant = get_qdrant_client(settings)
            collection = collection_name(settings.qdrant.collection_prefix)
            await asyncio.to_thread(
                ensure_collection, qdrant, name=collection, dimension=plan.dimension
            )
            written = await asyncio.to_thread(
                upsert_points, qdrant, collection=collection, points=plan.points
            )
            document.status = "ready"
            document.processing_status = "completed"
            document.processing_completed_at = datetime.now(UTC)
            owner_id = document.owner_id
            await session.flush()
            await commit_with_retry(session, operation="process_document:ready")
            logger.info(
                "Document processing complete",
                extra={
                    "document_id": str(document_id),
                    "chunks": len(plan.chunks),
                    "vectors": written,
                },
            )
            return {"ok": True, "chunks": len(plan.chunks), "vectors": written}
        except Exception as exc:
            # Roll back FIRST: the failed pipeline may have left the session
            # in a broken transaction state, and rolling back afterwards
            # would discard the failure marker (stuck on 'uploaded' forever).
            await session.rollback()
            document.status = "failed"
            document.processing_status = "failed"
            document.processing_error = str(exc)[:4000]
            try:
                await commit_with_retry(session, operation="process_document:failed")
            except Exception as commit_exc:
                logger.warning(
                    "Failed to persist processing failure status",
                    extra={
                        "document_id": str(document_id),
                        "error": str(commit_exc),
                    },
                )
                await session.rollback()
            logger.exception(
                "Document processing failed",
                extra={"document_id": str(document_id), "error": str(exc)},
            )
            raise
    # Session is closed and committed at this point: the WAL is fully
    # released so the auto-extract worker can open its own writer session
    # without hitting "database is locked" on the same file.
    if owner_id is not None:
        await _maybe_auto_extract_graph(document_id, owner_id)


@celery_app.task(name="app.workers.tasks.process_document")  # type: ignore[untyped-decorator]
def process_document(document_id: str) -> dict[str, object]:
    """Celery entrypoint: process one document by UUID string.

    Raises:
        ValueError: If ``document_id`` is not a valid UUID (non-retryable).
    """
    try:
        parsed = uuid.UUID(document_id)
    except (ValueError, TypeError) as exc:
        logger.error("Invalid document_id for processing", extra={"document_id": document_id})
        raise ValueError(f"Invalid document_id: {document_id}") from exc
    return asyncio.run(_process_async(parsed))


async def _extract_graph_async(owner_id: uuid.UUID, document_id: uuid.UUID) -> dict[str, object]:
    """Extract and store the knowledge graph for one owned document.

    Gracefully skips if the document is deleted between scheduling and
    execution (NotFoundError from ownership check, or a defensive
    IntegrityError on FK insert).
    """
    from sqlalchemy.exc import IntegrityError

    from app.core.dependencies import get_llm_provider
    from app.core.exceptions import NotFoundError
    from app.core.settings import get_settings
    from app.db.session import commit_with_retry, init_db_session_factory
    from app.services.graph_service import extract_and_store

    settings = get_settings()
    factory = init_db_session_factory(settings)
    llm = get_llm_provider(settings) if settings.llm.api_key else None
    async with factory() as session:
        try:
            counts = await extract_and_store(
                session, owner_id=owner_id, document_id=document_id, llm=llm
            )
            await commit_with_retry(session, operation="extract_graph")
        except NotFoundError:
            # Document was deleted between scheduling and execution: skip
            # without noise — this is an expected race in normal operation.
            logger.warning(
                "Graph extraction skipped: document not found or not owned",
                extra={"document_id": str(document_id)},
            )
            return {"ok": True, "skipped": True, "reason": "document_not_found"}
        except IntegrityError:
            # Defensive: FK constraint hit despite the re-ownership check
            # (extremely narrow window). Treat identically to NotFoundError.
            logger.warning(
                "Graph extraction skipped: document deleted during extraction (FK constraint)",
                extra={"document_id": str(document_id)},
            )
            return {"ok": True, "skipped": True, "reason": "document_deleted_during_extraction"}
        except Exception as exc:
            logger.exception(
                "Graph extraction failed",
                extra={"document_id": str(document_id), "error": str(exc)},
            )
            raise
        logger.info(
            "Graph extraction complete",
            extra={"document_id": str(document_id), **counts},
        )
        return {"ok": True, **counts}


@celery_app.task(name="app.workers.tasks.extract_graph")  # type: ignore[untyped-decorator]
def extract_graph(owner_id: str, document_id: str) -> dict[str, object]:
    """Celery entrypoint: extract the knowledge graph for one document.

    Raises:
        ValueError: If either ID is not a valid UUID (non-retryable).
    """
    try:
        owner = uuid.UUID(owner_id)
        parsed = uuid.UUID(document_id)
    except (ValueError, TypeError) as exc:
        logger.error(
            "Invalid IDs for graph extraction",
            extra={"owner_id": owner_id, "document_id": document_id},
        )
        raise ValueError(f"Invalid owner_id/document_id: {owner_id}/{document_id}") from exc
    return asyncio.run(_extract_graph_async(owner, parsed))


async def _maybe_auto_extract_graph(document_id: uuid.UUID, owner_id: uuid.UUID) -> None:
    """Auto-enqueue graph extraction after a document finishes processing.

    Best-effort: never raises. The user still has the manual
    ``/graph/extract`` endpoint for explicit re-runs.

    No sleep-and-hope here: the detached worker opens its own connection
    after this coroutine returns (the processing session is already
    committed and closed, releasing the SQLite writer), and the graph
    commit path retries transient lock contention explicitly.
    """
    try:
        from app.workers.celery_app import enqueue_task_detached

        enqueue_task_detached(
            task_name="app.workers.tasks.extract_graph",
            args=[str(owner_id), str(document_id)],
        )
    except Exception as exc:
        logger.warning(
            "Auto graph extraction scheduling failed",
            extra={"document_id": str(document_id), "error": str(exc)},
        )


__all__ = ["celery_app", "process_document", "extract_graph", "_maybe_auto_extract_graph"]
